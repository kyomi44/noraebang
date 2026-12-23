"""Phase 9.5: Unified Decoupled Dual-Head Per-Lane Endpoint Chooser (`S`, `E`).

Combines the decoupled `(start_i, end_i)` multi-family neural candidate chooser with Phase 9.4's
stop-closure vowel-bloom & homophone-ASR seam pre-pass under strict production parity and
Astra-audited safety invariants:

1. **Source-Verified Candidate Pool & Cloned-Anchor Deduplication:**
   Aligns `82ab`/`94a`, `621a`, `622`, `72ab`, `full_nano`, `win_nano` (strictly under the production
   `selected_windows` budget), `vit_base`, `vit_nano`, `cold`, `anchored` (strictly masked to `NaN`
   with `0` presence and `0` votes whenever `has_machine_anchors=False`), plus per-line CTC forced
   alignment (`fb`, `fn`, kept `NaN` on failure so `base`/`nano` are never double-counted).
   Matches every candidate per `(line_idx, word_idx)` with alphabetic token verification — never
   via flat song-wide word arrays.
2. **Phase 9.4 Stop-Closure Vowel-Bloom & Cluster/Homophone Features:**
   Runs `apply_corroborated_stop_bloom_seam_fusion` first and exposes `220 ms` stop-closure vowel-bloom
   SNR, `h`-digraph-safe consonant-cluster CTC peaks, near-homophone Free-ASR onset cues, `SwiftF0`
   pitch-step differentials, and silence-crossing release fractions directly to the `(S, E)` networks.
3. **Pure Deterministic NumPy Dual-Head (`P_good`, `P_harm`) 2-Layer SiLU MLP Ensemble:**
   Predicts both North Star boundary accuracy (`<= 160 ms` start, `<= 240 ms` end) and boundary damage
   (`> 1000 ms` severe error or breaking an already-accurate base boundary), requiring zero PyTorch
   or external ML runtime dependencies.
4. **Per-Lane `0.000 s`-Overlap Viterbi Decoder & Per-Lane Joint Line Protection Guard:**
   Decodes `lane 0` and `lane 1` (`_infer_physical_word_lanes_for_song`, 100% invariant to punctuation,
   parentheses, `role`, and `audio_route`) with strict millisecond non-overlap (`prev_end <= cur_start`)
   and lane-consistent joint line rollback protection (`0` newly introduced cross-line collisions).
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
from deepcuts.errors import DeepcutsError
from deepcuts.intra_phrase_fusion import _ascii_alpha_key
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
from deepcuts.sequence_selector import _infer_physical_word_lanes_for_song, _tokens_compatible
from deepcuts.singing_ctc_trellis import generate_singing_ctc_viterbi_song

_VOWELS = frozenset("aeiou")
_H_DIGRAPHS = frozenset({"th", "sh", "ch", "ph", "wh", "gh"})

ALL_CANDIDATE_FAMILIES: tuple[str, ...] = (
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
INDEPENDENT_VOTE_FAMILIES: tuple[str, ...] = (
    "82ab",
    "nano",
    "win",
    "vb",
    "vn",
    "cold",
    "anc",
)

START_FEATURE_DIM = 65
END_FEATURE_DIM = 58


def _valid_span(s: float | None, e: float | None) -> bool:
    return (
        s is not None
        and e is not None
        and math.isfinite(float(s))
        and math.isfinite(float(e))
        and 0.0 <= float(s) < float(e)
    )


APPROVED_HISTORICAL_PHASE95_CODE_SHAS: frozenset[str] = frozenset(
    {
        "5885183d00b99c81b225750e5ed0d93c2f2cffc5de981d15d1cb9881e585f84b",
    }
)


def compute_endpoint_chooser_code_sha256() -> str:
    """Hash `endpoint_chooser.py` and `seam_sequence_selector.py` for strict bundle provenance."""
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for rel in ("endpoint_chooser.py", "seam_sequence_selector.py"):
        h.update(f"=== {rel} ===\n".encode())
        h.update((pkg / rel).read_bytes())
        h.update(b"\n")
    return h.hexdigest()


@dataclass(frozen=True)
class DualHeadMLPWeights:
    """Pure-NumPy 2-layer SiLU MLP outputting `[logit_good, logit_harm]`."""

    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    W3: np.ndarray
    b3: np.ndarray

    def to_json_dict(self) -> dict[str, Any]:
        return {
            k: np.round(getattr(self, k).astype(np.float64), 6).tolist()
            for k in ("W1", "b1", "W2", "b2", "W3", "b3")
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any], expected_in_dim: int) -> DualHeadMLPWeights:
        w1 = np.asarray(d["W1"], dtype=np.float32)
        b1 = np.asarray(d["b1"], dtype=np.float32)
        w2 = np.asarray(d["W2"], dtype=np.float32)
        b2 = np.asarray(d["b2"], dtype=np.float32)
        w3 = np.asarray(d["W3"], dtype=np.float32)
        b3 = np.asarray(d["b3"], dtype=np.float32)
        if w1.ndim != 2 or w1.shape[0] != expected_in_dim:
            raise DeepcutsError(
                f"Invalid W1 shape {w1.shape} in Phase 9.5 bundle (expected in_dim={expected_in_dim})"
            )
        if w3.ndim != 2 or w3.shape[1] != 2 or b3.shape != (2,):
            raise DeepcutsError(f"Invalid dual-head W3/b3 shape {w3.shape}/{b3.shape}")
        return cls(W1=w1, b1=b1, W2=w2, b2=b2, W3=w3, b3=b3)


@dataclass(frozen=True)
class EndpointEnsembleHead:
    """Normalized feature scaler + multi-seed `DualHeadMLPWeights` ensemble for `S` or `E`."""

    in_dim: int
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    members: tuple[DualHeadMLPWeights, ...]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "in_dim": int(self.in_dim),
            "scaler_mean": np.round(self.scaler_mean.astype(np.float64), 6).tolist(),
            "scaler_std": np.round(self.scaler_std.astype(np.float64), 6).tolist(),
            "members": [m.to_json_dict() for m in self.members],
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any], expected_in_dim: int) -> EndpointEnsembleHead:
        in_dim = int(d["in_dim"])
        if in_dim != expected_in_dim:
            raise DeepcutsError(
                f"Phase 9.5 endpoint head dim mismatch: {in_dim} != {expected_in_dim}"
            )
        mu = np.asarray(d["scaler_mean"], dtype=np.float32)
        sd = np.asarray(d["scaler_std"], dtype=np.float32)
        if mu.shape != (expected_in_dim,) or sd.shape != (expected_in_dim,):
            raise DeepcutsError("Phase 9.5 scaler shape mismatch")
        members = tuple(DualHeadMLPWeights.from_json_dict(m, expected_in_dim) for m in d["members"])
        if not members:
            raise DeepcutsError("Phase 9.5 endpoint ensemble has zero members")
        return cls(in_dim=in_dim, scaler_mean=mu, scaler_std=sd, members=members)


@dataclass(frozen=True)
class FrozenEndpointChooserBundle:
    """SHA-256-verified JSON model bundle for Phase 9.5 Decoupled Dual-Head Endpoint Chooser."""

    schema_version: int
    model_id: str
    endpoint_chooser_code_sha256: str
    trained_song_count: int
    trained_artist_fold_count: int
    trained_artists: tuple[str, ...]
    jamendolyrics_used_in_training: bool
    give_way_used_in_training: bool
    use_expanded_pool: bool
    use_second_pass_windows: bool
    apply_stage94a_stop_bloom_prepass: bool
    tau: float
    lam: float
    harm_beta_s: float
    harm_beta_e: float
    line_guard_thresh: float
    start_head: EndpointEnsembleHead
    end_head: EndpointEnsembleHead
    oof_cv_summary: dict[str, Any]

    def to_payload_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "model_id": str(self.model_id),
            "endpoint_chooser_code_sha256": str(self.endpoint_chooser_code_sha256),
            "trained_song_count": int(self.trained_song_count),
            "trained_artist_fold_count": int(self.trained_artist_fold_count),
            "trained_artists": list(self.trained_artists),
            "jamendolyrics_used_in_training": bool(self.jamendolyrics_used_in_training),
            "give_way_used_in_training": bool(self.give_way_used_in_training),
            "use_expanded_pool": bool(self.use_expanded_pool),
            "use_second_pass_windows": bool(self.use_second_pass_windows),
            "apply_stage94a_stop_bloom_prepass": bool(self.apply_stage94a_stop_bloom_prepass),
            "tau": float(self.tau),
            "lam": float(self.lam),
            "harm_beta_s": float(self.harm_beta_s),
            "harm_beta_e": float(self.harm_beta_e),
            "line_guard_thresh": float(self.line_guard_thresh),
            "start_head": self.start_head.to_json_dict(),
            "end_head": self.end_head.to_json_dict(),
            "oof_cv_summary": dict(self.oof_cv_summary),
        }

    def save(self, path: Path) -> str:
        if self.jamendolyrics_used_in_training:
            raise DeepcutsError("Refusing to save Phase 9.5 bundle trained on JamendoLyrics!")
        if self.give_way_used_in_training:
            raise DeepcutsError("Refusing to save Phase 9.5 bundle trained on Give Way!")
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
    ) -> tuple[FrozenEndpointChooserBundle, str]:
        if not path.exists() or not path.is_file():
            raise DeepcutsError(f"Missing Phase 9.5 endpoint chooser bundle: {path}")
        raw = json.loads(path.read_text("utf-8"))
        claimed_sha = str(raw.get("bundle_sha256", ""))
        core = {k: v for k, v in raw.items() if k != "bundle_sha256"}
        canon = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != claimed_sha:
            raise DeepcutsError(
                f"Tampered Phase 9.5 bundle at {path}: expected {claimed_sha}, got {actual_sha}"
            )
        if int(core.get("schema_version", 0)) != 1:
            raise DeepcutsError(f"Invalid Phase 9.5 schema_version in {path}")
        if "endpoint_chooser_code_sha256" not in core:
            raise DeepcutsError(f"Bundle at {path} is not a Phase 9.5 endpoint chooser bundle")
        if bool(core["jamendolyrics_used_in_training"]):
            raise DeepcutsError("External JamendoLyrics must never be used in training!")
        if bool(core.get("give_way_used_in_training", False)):
            raise DeepcutsError("Diagnostic Give Way must never be used in training!")

        code_sha = str(core["endpoint_chooser_code_sha256"])
        if verify_code_sha:
            live_sha = compute_endpoint_chooser_code_sha256()
            if code_sha != live_sha and code_sha not in APPROVED_HISTORICAL_PHASE95_CODE_SHAS:
                raise DeepcutsError(
                    f"Phase 9.5 code-drift failure: bundle {code_sha[:12]} != live {live_sha[:12]}"
                )
        bundle = cls(
            schema_version=int(core["schema_version"]),
            model_id=str(core["model_id"]),
            endpoint_chooser_code_sha256=code_sha,
            trained_song_count=int(core["trained_song_count"]),
            trained_artist_fold_count=int(core["trained_artist_fold_count"]),
            trained_artists=tuple(str(x) for x in core["trained_artists"]),
            jamendolyrics_used_in_training=bool(core["jamendolyrics_used_in_training"]),
            give_way_used_in_training=bool(core.get("give_way_used_in_training", False)),
            use_expanded_pool=bool(core["use_expanded_pool"]),
            use_second_pass_windows=bool(core["use_second_pass_windows"]),
            apply_stage94a_stop_bloom_prepass=bool(
                core.get("apply_stage94a_stop_bloom_prepass", True)
            ),
            tau=float(core["tau"]),
            lam=float(core["lam"]),
            harm_beta_s=float(core["harm_beta_s"]),
            harm_beta_e=float(core["harm_beta_e"]),
            line_guard_thresh=float(core["line_guard_thresh"]),
            start_head=EndpointEnsembleHead.from_json_dict(core["start_head"], START_FEATURE_DIM),
            end_head=EndpointEnsembleHead.from_json_dict(core["end_head"], END_FEATURE_DIM),
            oof_cv_summary=dict(core.get("oof_cv_summary", {})),
        )
        return (bundle, actual_sha)


@dataclass(frozen=True)
class EndpointChooserResult:
    """Output of `run_canonical_phase95_endpoint_chooser`."""

    lines: list[Line]
    changed_words_count: int
    changed_starts_count: int
    changed_ends_count: int
    stage94a_prepass_edits_count: int
    second_pass_windows_requested: int


def _word_ctc_dp(
    P: np.ndarray, char_ids: list[int], a_s: float, b_s: float, frame_s: float
) -> float:
    i0 = max(0, int(round(a_s / frame_s)))
    i1 = min(P.shape[1], max(int(round(b_s / frame_s)), i0 + 2))
    Q = P[:, i0:i1]
    T = Q.shape[1]
    n = len(char_ids)
    if n == 0 or T == 0:
        return -3.0
    if n > T:
        return -8.0
    B = Q[0]
    E = Q[char_ids]
    d = np.full(n, -1e9, dtype=np.float64)
    d[0] = float(E[0, 0])
    pre = 0.0
    for t in range(1, T):
        stay = d + np.maximum(E[:, t], B[t])
        step = np.empty_like(d)
        step[0] = -1e9
        step[1:] = d[:-1] + E[1:, t]
        st = np.maximum(stay, step)
        pre += float(B[t - 1])
        if pre + float(E[0, t]) > st[0]:
            st[0] = pre + float(E[0, t])
        d = st
    return float(max(-12.0, (d[-1] - float(Q.max(axis=0).sum())) / n))


def _line_ctc_forced_align(
    P: np.ndarray, word_char_ids: list[list[int]], a_s: float, b_s: float, frame_s: float
) -> np.ndarray:
    i0 = max(0, int(a_s / frame_s))
    i1 = min(P.shape[1], int(b_s / frame_s) + 1)
    states = [0]
    owners = [-1]
    for wi, chars in enumerate(word_char_ids):
        for ch in chars:
            states.extend([ch, 0])
            owners.extend([wi, -1])
    st = np.asarray(states, dtype=np.int32)
    n = len(st)
    R = np.full((len(word_char_ids), 2), np.nan, dtype=np.float64)
    Q = P[:, i0:i1]
    T = Q.shape[1]
    if n < 3 or n // 2 + 2 > T:
        return R
    no_skip = np.array([j % 2 == 0 or j < 3 or st[j] == st[j - 2] for j in range(n)], dtype=bool)
    d = np.full(n, -1e9, dtype=np.float64)
    d[:2] = Q[st[:2], 0]
    bp = np.zeros((T, n), dtype=np.int8)
    idx = np.arange(n)
    for t in range(1, T):
        s1 = np.empty(n, dtype=np.float64)
        s1[0] = -1e9
        s1[1:] = d[:-1]
        s2 = np.empty(n, dtype=np.float64)
        s2[:2] = -1e9
        s2[2:] = d[:-2]
        s2[no_skip] = -1e9
        z = np.vstack((d, s1, s2))
        k = z.argmax(axis=0)
        bp[t] = k
        d = z[k, idx] + Q[st, t]
    j = n - 1 if d[-1] >= d[-2] else n - 2
    for t in range(T - 1, -1, -1):
        w = owners[j]
        if w >= 0:
            ts = (i0 + t) * frame_s
            te = (i0 + t + 1) * frame_s
            R[w, 0] = ts
            if math.isnan(R[w, 1]) or te > R[w, 1]:
                R[w, 1] = te
        j = max(0, j - int(bp[t, j]))
    return R


def extract_aligned_family_array(
    base_lines: list[Line],
    cand_lines: list[Line] | None,
) -> np.ndarray:
    """Align candidate family to `base_lines` per `(line_idx, word_idx)` with alphabetic parity check."""
    total_w = sum(len(ln.words) for ln in base_lines)
    arr = np.full((total_w, 2), np.nan, dtype=np.float64)
    if cand_lines is None or len(cand_lines) != len(base_lines):
        return arr
    k = 0
    for bln, cln in zip(base_lines, cand_lines, strict=True):
        if len(cln.words) == len(bln.words):
            for bw, cw in zip(bln.words, cln.words, strict=True):
                if _tokens_compatible(bw.text, cw.text) and _valid_span(cw.start, cw.end):
                    arr[k, 0] = float(cw.start)
                    arr[k, 1] = float(cw.end)
                k += 1
        else:
            k += len(bln.words)
    return arr


def build_endpoint_lattice_features(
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
    use_expanded_pool: bool = True,
    truth_lines: list[Line] | None = None,
    legacy_pre_p971_compat: bool = False,
) -> dict[str, Any]:
    """Construct editorial-invariant, source-deduplicated `(S, E)` endpoint candidate arrays."""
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
    flux = _arr("articulatory_flux")
    note_step = _arr("note_step_st")

    ctc_map = profile.ctc_char_log_posteriors or {}
    ctc_keys = [k for k in sorted(ctc_map) if k not in ("_", "|", " ")]
    ks = ["_"] + ctc_keys
    P = (
        np.stack([np.asarray(ctc_map[k], dtype=np.float32) for k in ks])
        if "_" in ctc_map
        else np.zeros((1, max(1, NF)), dtype=np.float32)
    )
    ch_ix = {k: i for i, k in enumerate(ks)}
    NC = P.shape[1]

    ce = np.r_[0.0, np.cumsum(eff, dtype=np.float64)]
    cs = np.r_[0.0, np.cumsum((eff < breath_fl).astype(np.float64))]
    cv = np.r_[0.0, np.cumsum((vo > 0).astype(np.float64))]

    def fr(t: float) -> int:
        return int(min(max(0, NF - 1), max(0, round(t / F))))

    def mean_c(c: np.ndarray, a: float, b: float) -> float:
        if NF == 0:
            return 0.0
        ia = fr(a)
        ib = min(NF, max(fr(b), ia + 1))
        ia = min(ia, max(0, ib - 1))
        return float((c[ib] - c[ia]) / max(1, ib - ia))

    def mx_a(x: np.ndarray, a: float, b: float) -> float:
        if NF == 0:
            return 0.0
        i0 = min(fr(a), fr(b))
        i1 = min(NF - 1, max(fr(a), fr(b)))
        return float(x[i0 : i1 + 1].max()) if i1 >= i0 else 0.0

    def pk_ctc(ci: int, a: float, b: float) -> float:
        if ci <= 0 or ci >= P.shape[0]:
            return 0.0
        i0 = max(0, int(round(a / F)))
        i1 = min(NC, int(round(b / F)) + 1)
        if i1 <= i0:
            return 0.0
        return float(np.exp(float(P[ci, i0:i1].max())))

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
            p1 = pk_ctc(ch_ix.get(akey[1], 0), a, b + 0.05)
            return max(p0, 0.92 * p1)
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

    lanes_2d = _infer_physical_word_lanes_for_song(base_lines)

    words_meta: list[tuple[int, int, str, int]] = []
    exact_cue_arr: list[float] = []
    phon_cue_arr: list[float] = []
    has_win_arr: list[bool] = []
    cov_set = set(win_cov)
    for li, ln in enumerate(base_lines):
        for wi, w in enumerate(ln.words):
            akey = _ascii_alpha_key(w.text)
            words_meta.append((li, wi, akey, lanes_2d[li][wi]))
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
            exact_cue_arr.append(float(ec) if ec is not None else np.nan)
            phon_cue_arr.append(float(pc) if pc is not None else np.nan)
            has_win_arr.append(li in cov_set)

    n = len(words_meta)
    line_arr = np.array([m[0] for m in words_meta], dtype=np.int32)
    lane_arr = np.array([m[3] for m in words_meta], dtype=np.int32)
    ecue = np.array(exact_cue_arr, dtype=np.float64)
    pcue = np.array(phon_cue_arr, dtype=np.float64)
    hasw = np.array(has_win_arr, dtype=bool)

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
    }
    if not legacy_pre_p971_compat and n > 0:
        A["win"][~hasw] = np.nan
    if use_expanded_pool:
        vit_seed = lines_72ab if lines_72ab is not None else base_lines
        vit_cues = (
            extract_unambiguous_asr_cues_for_lines(vit_seed, clean_chunks)
            if (not legacy_pre_p971_compat and clean_chunks)
            else None
        )
        eff_vb = (
            vit_base_lines
            if vit_base_lines is not None
            else generate_singing_ctc_viterbi_song(vit_seed, profile, asr_cues=vit_cues)
        )
        eff_vn = (
            vit_nano_lines
            if vit_nano_lines is not None
            else generate_singing_ctc_viterbi_song(full_nano_lines, profile, asr_cues=vit_cues)
        )
        A["vb"] = extract_aligned_family_array(base_lines, eff_vb)
        A["vn"] = extract_aligned_family_array(base_lines, eff_vn)
        A["cold"] = extract_aligned_family_array(base_lines, cold_lines)
        # Source-determined missing-anchor mask: NEVER double-count Cold when has_machine_anchors is False!
        A["anc"] = (
            extract_aligned_family_array(base_lines, anchored_lines)
            if bool(has_machine_anchors)
            else np.full((n, 2), np.nan, dtype=np.float64)
        )
    else:
        for k_empty in ("vb", "vn", "cold", "anc"):
            A[k_empty] = np.full((n, 2), np.nan, dtype=np.float64)

    char_ids = [[ch_ix[c] for c in m[2] if c in ch_ix] for m in words_meta]
    vow_cnt = [
        max(
            1,
            sum(
                1
                for idx_c, c in enumerate(m[2])
                if (c in _VOWELS or c == "y")
                and (idx_c == 0 or (m[2][idx_c - 1] not in _VOWELS and m[2][idx_c - 1] != "y"))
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
                            [char_ids[idx_w] for idx_w in q],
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
    for li in np.unique(line_arr):
        q = line_arr == li
        for f in D:
            vals = D[f][q]
            valid_v = vals[vals > -11.5]
            ln_dp[f][int(li)] = float(np.mean(np.maximum(valid_v, -8.0))) if len(valid_v) else -8.0
        d_nb = np.abs(A["nano"][q, 0] - base[q, 0])
        dw_nb = np.abs(A["win"][q, 0] - base[q, 0])
        sg = A["nano"][q, 0] - base[q, 0]
        fin_d = d_nb[np.isfinite(d_nb)]
        fin_dw = dw_nb[np.isfinite(dw_nb)]
        fin_sg = sg[np.isfinite(sg)]
        span_n = (
            float(A["nano"][q, 1][-1] - A["nano"][q, 0][0])
            if np.isfinite(A["nano"][q]).all()
            else float(base[q, 1][-1] - base[q, 0][0])
        )
        span_b = max(0.2, float(base[q, 1][-1] - base[q, 0][0]))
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
        float(np.mean([ln_dp["nano"][int(li_v)] - ln_dp["82ab"][int(li_v)] for li_v in line_arr]))
        if n > 0
        else 0.0,
    )

    prev_in_lane = np.full(n, -1, dtype=np.int32)
    next_in_lane = np.full(n, -1, dtype=np.int32)
    last_seen = {-1: -1, 0: -1, 1: -1}
    for k in range(n):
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

    for k in range(n):
        li = int(line_arr[k])
        akey = words_meta[k][2]
        pk_prev = int(prev_in_lane[k])
        pk_next = int(next_in_lane[k])
        same_line_prev = pk_prev >= 0 and int(line_arr[pk_prev]) == li
        same_line_next = pk_next >= 0 and int(line_arr[pk_next]) == li

        b0, b1 = float(base[k, 0]), float(base[k, 1])
        nx = float(base[pk_next, 0]) if pk_next >= 0 else b1 + 5.0
        pe = float(base[pk_prev, 1]) if pk_prev >= 0 else 0.0
        best_cue = (
            float(ecue[k])
            if math.isfinite(ecue[k])
            else (float(pcue[k]) if math.isfinite(pcue[k]) else np.nan)
        )
        is_exact_cue = float(math.isfinite(ecue[k]))
        is_phon_cue = float(math.isfinite(pcue[k]))

        raw_sc = [(float(A[f][k, 0]), f) for f in ALL_CANDIDATE_FAMILIES]
        if math.isfinite(ecue[k]):
            raw_sc.append((float(ecue[k]), "cue"))
        if math.isfinite(pcue[k]):
            raw_sc.append((float(pcue[k]), "pcue"))
        SC = _dedup_times(raw_sc, 0.015)

        vote_starts = np.array(
            [A[f][k, 0] for f in INDEPENDENT_VOTE_FAMILIES if math.isfinite(A[f][k, 0])]
            + ([best_cue] if math.isfinite(best_cue) else []),
            dtype=np.float64,
        )
        n_avail_sources = float(max(1, len(vote_starts)))

        lc_char = char_ids[k][-1] if char_ids[k] else 0
        loc_idxs = [
            j
            for j in range(max(0, k - 3), min(n, k + 4))
            if j != k and int(line_arr[j]) == li and int(lane_arr[j]) == int(lane_arr[k])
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

            feat_s = (
                [float(f in fs) for f in ALL_CANDIDATE_FAMILIES]
                + [float("cue" in fs), float("pcue" in fs), has_anc_f]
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
        EC = _dedup_times(raw_ec, 0.015)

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
                    has_anc_f,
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
                ]
                + list(ag_line[li])
                + list(song_ag)
            )
            Re.append((k, t, feat_e))

    def _pack(rows: list[tuple[int, float, list[float]]], expected_dim: int):
        if not rows:
            return (
                np.zeros(0, dtype=np.int32),
                np.zeros(0, dtype=np.float64),
                np.zeros((0, expected_dim), dtype=np.float32),
            )
        mat = np.nan_to_num(
            np.array([r[2] for r in rows], dtype=np.float32), nan=0.0, posinf=5.0, neginf=-20.0
        )
        assert mat.shape[1] == expected_dim, f"Feature dim {mat.shape[1]} != {expected_dim}"
        return (
            np.array([r[0] for r in rows], dtype=np.int32),
            np.array([r[1] for r in rows], dtype=np.float64),
            mat,
        )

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
                if _valid_span(ts_v, te_v):
                    T[blk.a + off, 0] = float(ts_v)
                    T[blk.a + off, 1] = float(te_v)

    return {
        "S": _pack(Rs, START_FEATURE_DIM),
        "E": _pack(Re, END_FEATURE_DIM),
        "line": line_arr,
        "lane": lane_arr,
        "base": base,
        "T": T,
    }


def _silu_fwd(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
    return z * sig, sig


def _silu_bwd(grad_out: np.ndarray, z: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return grad_out * sig * (1.0 + z * (1.0 - sig))


def fit_dual_head_mlp(
    X: np.ndarray,
    y_good: np.ndarray,
    y_harm: np.ndarray,
    w: np.ndarray,
    seed: int,
    *,
    epochs: int = 55,
    hidden: int = 48,
    lr: float = 3e-3,
    weight_decay: float = 3e-2,
    dropout: float = 0.25,
    batch_size: int = 512,
) -> DualHeadMLPWeights:
    """Fit one deterministic 2-layer SiLU dual-head MLP in pure vectorized NumPy."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = (rng.standard_normal((d, hidden)) * math.sqrt(2.0 / max(1, d))).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = (rng.standard_normal((hidden, hidden)) * math.sqrt(2.0 / max(1, hidden))).astype(
        np.float32
    )
    b2 = np.zeros(hidden, dtype=np.float32)
    W3 = (rng.standard_normal((hidden, 2)) * math.sqrt(1.0 / max(1, hidden))).astype(np.float32)
    b3 = np.zeros(2, dtype=np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    is_matrix = [True, False, True, False, True, False]
    m_st = [np.zeros_like(p) for p in params]
    v_st = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_t = 0

    Y = np.stack([y_good, y_harm], axis=1).astype(np.float32)
    W_col = w[:, None].astype(np.float32)
    keep = np.float32(1.0 - dropout)
    col_scale = np.array([[1.0, 1.5]], dtype=np.float32)

    for ep in range(epochs):
        cur_lr = np.float32(0.5 * lr * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        for start_i in range(0, n, batch_size):
            idx = perm[start_i : start_i + batch_size]
            xb = X[idx]
            yb = Y[idx]
            wb = W_col[idx]
            bs = np.float32(max(1, len(idx)))

            z1 = xb @ W1 + b1
            a1, s1 = _silu_fwd(z1)
            if dropout > 0.0:
                m1 = (rng.random(a1.shape, dtype=np.float32) < keep) / keep
                a1d = a1 * m1
            else:
                a1d = a1
            z2 = a1d @ W2 + b2
            a2, s2 = _silu_fwd(z2)
            if dropout > 0.0:
                m2 = (rng.random(a2.shape, dtype=np.float32) < keep) / keep
                a2d = a2 * m2
            else:
                a2d = a2
            logits = a2d @ W3 + b3
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

            dlogits = (probs - yb) * wb * col_scale / bs
            gW3 = a2d.T @ dlogits
            gb3 = dlogits.sum(axis=0)
            da2 = dlogits @ W3.T
            if dropout > 0.0:
                da2 = da2 * m2
            dz2 = _silu_bwd(da2, z2, s2)
            gW2 = a1d.T @ dz2
            gb2 = dz2.sum(axis=0)
            da1 = dz2 @ W2.T
            if dropout > 0.0:
                da1 = da1 * m1
            dz1 = _silu_bwd(da1, z1, s1)
            gW1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            step_t += 1
            bc1 = np.float32(1.0 - beta1**step_t)
            bc2 = np.float32(1.0 - beta2**step_t)
            for pi, (p, g, ism) in enumerate(zip(params, grads, is_matrix, strict=True)):
                if ism and weight_decay > 0.0:
                    p -= cur_lr * np.float32(weight_decay) * p
                m_st[pi] = np.float32(beta1) * m_st[pi] + np.float32(1.0 - beta1) * g
                v_st[pi] = np.float32(beta2) * v_st[pi] + np.float32(1.0 - beta2) * (g * g)
                m_hat = m_st[pi] / bc1
                v_hat = v_st[pi] / bc2
                p -= cur_lr * m_hat / (np.sqrt(v_hat) + np.float32(eps))

    return DualHeadMLPWeights(W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3)


def fit_endpoint_ensemble_heads(
    records_by_song: dict[str, dict[str, Any]],
    train_songs: list[str],
    *,
    seeds: int = 4,
    epochs: int = 55,
    hidden: int = 48,
) -> tuple[EndpointEnsembleHead, EndpointEnsembleHead]:
    """Fit `(start_head, end_head)` dual-head MLP ensembles over `train_songs`."""
    heads: dict[str, EndpointEnsembleHead] = {}
    for q, lim, dim in (("S", 0.16, START_FEATURE_DIM), ("E", 0.24, END_FEATURE_DIM)):
        col = 0 if q == "S" else 1
        Xs, yg_l, yh_l, ws = [], [], [], []
        for s in train_songs:
            r = records_by_song[s]
            k_idx, t_arr, x_mat = r[q]
            if len(k_idx) == 0:
                continue
            T = r["T"][k_idx, col]
            b_err = np.abs(r["base"][k_idx, col] - T)
            valid = np.isfinite(T)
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
        members = tuple(
            fit_dual_head_mlp(
                X_norm,
                yg_all,
                yh_all,
                w_all,
                seed=100 * (col + 1) + z,
                epochs=epochs,
                hidden=hidden,
            )
            for z in range(seeds)
        )
        heads[q] = EndpointEnsembleHead(in_dim=dim, scaler_mean=mu, scaler_std=sd, members=members)
    return (heads["S"], heads["E"])


def predict_endpoint_probabilities(
    start_head: EndpointEnsembleHead,
    end_head: EndpointEnsembleHead,
    record: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Predict `(S_good, S_harm, E_good, E_harm)` probabilities in pure NumPy."""
    out: dict[str, np.ndarray] = {}
    for q, head in (("S", start_head), ("E", end_head)):
        x_raw = record[q][2]
        if len(x_raw) == 0:
            out[q + "_good"] = np.zeros(0, dtype=np.float32)
            out[q + "_harm"] = np.zeros(0, dtype=np.float32)
            continue
        x_norm = np.clip((x_raw - head.scaler_mean) / head.scaler_std, -6.0, 6.0).astype(np.float32)
        pgs, phs = [], []
        for m in head.members:
            a1, _ = _silu_fwd(x_norm @ m.W1 + m.b1)
            a2, _ = _silu_fwd(a1 @ m.W2 + m.b2)
            logits = a2 @ m.W3 + m.b3
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            pgs.append(probs[:, 0])
            phs.append(probs[:, 1])
        out[q + "_good"] = np.mean(pgs, axis=0)
        out[q + "_harm"] = np.mean(phs, axis=0)
    return out


def decode_per_lane_endpoints(
    record: dict[str, Any],
    preds: dict[str, np.ndarray],
    *,
    tau: float = 0.08,
    lam: float = 0.15,
    harm_beta_s: float = 0.14,
    harm_beta_e: float = 0.22,
    line_guard_thresh: float = 0.0,
) -> np.ndarray:
    """Decode globally optimal non-overlapping `(start, end)` per physical acoustic lane (`0` and `1`)."""
    n = len(record["line"])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    ks, ts, _ = record["S"]
    ke, te, _ = record["E"]
    b = record["base"]
    out = np.round(b.copy(), 3)
    lanes = record["lane"]
    lines = record["line"]

    Si = [np.flatnonzero(ks == k) for k in range(n)]
    Ei = [np.flatnonzero(ke == k) for k in range(n)]

    word_chosen_util = np.zeros(n, dtype=np.float64)
    word_base_util = np.zeros(n, dtype=np.float64)

    for lane_id in (0, 1):
        lane_words = [k for k in range(n) if int(lanes[k]) == lane_id]
        if not lane_words:
            continue
        V: np.ndarray | None = None
        bp: list[tuple[np.ndarray, np.ndarray]] = []
        s_round_list: list[np.ndarray] = []
        e_round_list: list[np.ndarray] = []
        u_mats: list[np.ndarray] = []

        for idx_pos, k in enumerate(lane_words):
            s = np.round(ts[Si[k]], 3)
            e = np.round(te[Ei[k]], 3)
            s_round_list.append(s)
            e_round_list.append(e)

            pg_s = np.clip(preds["S_good"][Si[k]], 0.0, 1.0)
            pg_e = np.clip(preds["E_good"][Ei[k]], 0.0, 1.0)
            u = (
                pg_s[:, None] * pg_e[None, :]
                + lam * (pg_s[:, None] + pg_e[None, :])
                - harm_beta_s * preds["S_harm"][Si[k]][:, None]
                - harm_beta_e * preds["E_harm"][Ei[k]][None, :]
            )
            is_base_s = (np.abs(s - round(float(b[k, 0]), 3)) < 0.016)[:, None]
            is_base_e = (np.abs(e - round(float(b[k, 1]), 3)) < 0.016)[None, :]
            u = u + tau * (is_base_s * 1.0 + is_base_e * 1.0)
            u[(e[None, :] - s[:, None]) < 0.040] = -1e6
            u_mats.append(u)

            bi_s = int(np.argmin(np.abs(s - round(float(b[k, 0]), 3))))
            bi_e = int(np.argmin(np.abs(e - round(float(b[k, 1]), 3))))
            word_base_util[k] = float(u[bi_s, bi_e])

            if V is None:
                J = np.zeros(len(s), dtype=np.float64)
                a = np.zeros(len(s), dtype=np.int32)
            else:
                prev_k = lane_words[idx_pos - 1]
                ep = e_round_list[idx_pos - 1]
                base_ov = round(float(b[k, 0]), 3) < round(float(b[prev_k, 1]), 3) - 1e-4
                ok = (ep[None, :] <= s[:, None]) | base_ov
                q = np.where(ok, V[None, :], V[None, :] - 1e5)
                a = q.argmax(axis=1).astype(np.int32)
                J = q.max(axis=1)
            c = J[:, None] + u
            bs = c.argmax(axis=0).astype(np.int32)
            V = c.max(axis=0)
            bp.append((a, bs))

        assert V is not None
        j = int(V.argmax())
        for idx_pos in range(len(lane_words) - 1, -1, -1):
            k = lane_words[idx_pos]
            a, bs = bp[idx_pos]
            i_s = int(bs[j])
            out[k, 0] = s_round_list[idx_pos][i_s]
            out[k, 1] = e_round_list[idx_pos][j]
            word_chosen_util[k] = float(u_mats[idx_pos][i_s, j])
            j = int(a[i_s])

        if line_guard_thresh > 0.0:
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
            for seg_i, (plans, adv, _idx_arr) in enumerate(parts):
                for st_id, prop in enumerate(plans):
                    if seg_i == 0:
                        opts = [(0.0, None)]
                    else:
                        opts = [
                            (vals[(seg_i - 1, prev_st)], prev_st)
                            for prev_st in (0, 1)
                            if prev_st == st_id
                            or round(float(parts[seg_i - 1][0][prev_st][-1, 1]), 3)
                            <= round(float(prop[0, 0]), 3)
                        ]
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

    return out


def apply_endpoint_array_to_lines(base_lines: list[Line], arr: np.ndarray) -> list[Line]:
    out_lines: list[Line] = []
    k = 0
    for ln in base_lines:
        new_words = []
        for w in ln.words:
            new_words.append(
                w.model_copy(
                    update={"start": round(float(arr[k, 0]), 3), "end": round(float(arr[k, 1]), 3)}
                )
            )
            k += 1
        out_lines.append(ln.model_copy(update={"words": new_words}))
    return out_lines


def run_canonical_phase95_endpoint_chooser(
    base_lines: list[Line],
    full_nano_lines: list[Line],
    asr_doc: dict[str, Any] | None,
    selected_windows: list[dict[str, Any]],
    profile: Any,
    bundle: FrozenEndpointChooserBundle,
    *,
    lines_621a: list[Line] | None = None,
    lines_622: list[Line] | None = None,
    lines_72ab: list[Line] | None = None,
    cold_lines: list[Line] | None = None,
    anchored_lines: list[Line] | None = None,
    has_machine_anchors: bool = False,
    vit_base_lines: list[Line] | None = None,
    vit_nano_lines: list[Line] | None = None,
) -> EndpointChooserResult:
    """Authoritative Phase 9.5 pipeline/benchmark/freeze execution path."""
    if not base_lines or not any(ln.words for ln in base_lines):
        return EndpointChooserResult(
            lines=list(base_lines),
            changed_words_count=0,
            changed_starts_count=0,
            changed_ends_count=0,
            stage94a_prepass_edits_count=0,
            second_pass_windows_requested=0,
        )

    pre_ov = count_evaluation_lane_overlaps(base_lines, base_lines)[:2]
    working_base = base_lines
    prepass_edits = 0
    if bundle.apply_stage94a_stop_bloom_prepass:
        working_base, prepass_list = apply_corroborated_stop_bloom_seam_fusion(
            base_lines, full_nano_lines, asr_doc, selected_windows, profile
        )
        prepass_edits = len(prepass_list)

    rec = build_endpoint_lattice_features(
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
        use_expanded_pool=bundle.use_expanded_pool,
    )
    preds = predict_endpoint_probabilities(bundle.start_head, bundle.end_head, rec)
    arr = decode_per_lane_endpoints(
        rec,
        preds,
        tau=bundle.tau,
        lam=bundle.lam,
        harm_beta_s=bundle.harm_beta_s,
        harm_beta_e=bundle.harm_beta_e,
        line_guard_thresh=bundle.line_guard_thresh,
    )
    out_lines = apply_endpoint_array_to_lines(working_base, arr)

    post_ov = count_evaluation_lane_overlaps(out_lines, base_lines)[:2]
    if post_ov[0] > pre_ov[0] or post_ov[1] > pre_ov[1]:
        raise DeepcutsError(
            f"Phase 9.5 endpoint chooser created intra-lane overlap(s): {pre_ov} -> {post_ov}"
        )

    ch_w = ch_s = ch_e = 0
    for la, lb in zip(base_lines, out_lines, strict=True):
        for wa, wb in zip(la.words, lb.words, strict=True):
            ds = abs(float(wa.start or 0.0) - float(wb.start or 0.0)) > 1e-4
            de = abs(float(wa.end or 0.0) - float(wb.end or 0.0)) > 1e-4
            if ds:
                ch_s += 1
            if de:
                ch_e += 1
            if ds or de:
                ch_w += 1

    return EndpointChooserResult(
        lines=out_lines,
        changed_words_count=ch_w,
        changed_starts_count=ch_s,
        changed_ends_count=ch_e,
        stage94a_prepass_edits_count=prepass_edits,
        second_pass_windows_requested=0,
    )
