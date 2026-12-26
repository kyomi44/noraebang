#!/usr/bin/env python3
"""Prospective Unseen-Artist Pre-Inspection Blind Freeze Runner (Phase 5.7 + Phase 5.8 Dual-Lane).

Executes and cryptographically seals ALL 20 prospective evaluation arms (LRC-Available + Anchor-Free,
including Phase 5.8 Dual-Lane stem-separated arms) on a fresh unseen artist recording BEFORE any
human or agent inspects generated word timestamps:
- `cold`, `anchored`, `phase54_baseline`, `cohere_nano_10ms_raw`
- `p1b_audio_parity`, `full_p2`, `selective_p2`, `p1b_plus_p3`, `full_p2_plus_p3`, `selective_p2_plus_p3`
- `p1b_plus_p3_plus_p58_dual_lane`, `selective_p2_plus_p3_plus_p58_dual_lane`
- `anchor_free_phase54_baseline`, `anchor_free_p1b`, `anchor_free_full_p2`, `anchor_free_selective_p2`,
  `anchor_free_p1b_plus_p3`, `anchor_free_selective_p2_plus_p3`,
  `anchor_free_p1b_plus_p3_plus_p58_dual_lane`, `anchor_free_selective_p2_plus_p3_plus_p58_dual_lane`

Prints ONLY aggregate counts and cryptographic SHA-256 digests to stdout (zero timestamps printed!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deepcuts.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def _git_head_full() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


_VERIFIED_FROZEN_BUNDLE_CACHE: dict[tuple[object, ...], tuple[object, ...]] = {}


def _load_frozen_bundle_cached(
    loader_fn: object,
    path: Path,
    code_sha_fn: object | None = None,
    **kwargs: object,
) -> tuple[object, ...]:
    """Cache verified immutable `@dataclass(frozen=True)` frozen bundles by `(loader_fn, file_sha256, live_code_sha, kwargs)`.

    Eliminates ~30 MB/call of redundant Python JSON re-parsing across multi-track batch freezes and
    test suites while guaranteeing 0% stale cache hits if any bundle file or transitive source file
    changes on disk.
    """
    call_fn = loader_fn  # type: ignore[assignment]
    if not path.exists() or not path.is_file():
        return call_fn(path, **kwargs)  # type: ignore[operator]
    raw_file_sha = hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    live_code_sha = code_sha_fn() if callable(code_sha_fn) else ""
    cache_key = (loader_fn, raw_file_sha, live_code_sha, tuple(sorted(kwargs.items())))
    cached = _VERIFIED_FROZEN_BUNDLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    loaded = call_fn(path, **kwargs)  # type: ignore[operator]
    _VERIFIED_FROZEN_BUNDLE_CACHE[cache_key] = loaded
    return loaded


def _lines_dump(lines: list) -> list[dict[str, object]]:
    return [ln.model_dump(exclude_none=True) for ln in lines]


def _write_text_exclusive(path: Path, payload: str) -> None:
    """Create `path` with OS-level exclusive-create (`O_CREAT | O_EXCL`); never overwrite."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(payload)


def validate_blind_freeze_preconditions(song_root: Path, out_freeze_path: Path) -> None:
    """Fail closed BEFORE any inference or file mutation if `out_freeze_path` exists or `song_root`
    is already ear-verified or already carries a sealed blind-freeze snapshot/cache.
    """
    from deepcuts.errors import DeepcutsError

    if not song_root.exists() or not song_root.is_dir():
        raise DeepcutsError(f"Song directory does not exist: {song_root}")
    if out_freeze_path.exists():
        raise DeepcutsError(f"Refusing to overwrite existing blind freeze file: {out_freeze_path}")

    aln_p = song_root / "alignment.json"
    if aln_p.exists():
        try:
            aln_doc = json.loads(aln_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(f"Unreadable alignment.json in {song_root}: {exc}") from exc
        if isinstance(aln_doc, dict) and bool(aln_doc.get("ear_verified")):
            raise DeepcutsError(f"Refusing blind freeze on locked ear_verified song: {aln_p}")

    room_p = song_root / "out" / "studio_room.json"
    if room_p.exists():
        try:
            room_doc = json.loads(room_p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DeepcutsError(f"Unreadable studio_room.json in {song_root}: {exc}") from exc
        meta_doc = room_doc.get("meta") if isinstance(room_doc, dict) else None
        if isinstance(meta_doc, dict) and bool(meta_doc.get("ear_verified")):
            raise DeepcutsError(
                f"Refusing blind freeze on locked ear_verified studio room: {room_p}"
            )

    for protected_name in (
        "alignment.oneshot_snapshot.json",
        "alignment.review_draft_snapshot.json",
        "cohere_nano_cache.json",
    ):
        prot_p = song_root / protected_name
        if prot_p.exists():
            raise DeepcutsError(
                f"Refusing blind freeze because sealed artifact already exists: {prot_p}"
            )


FRONTIER_PROSPECTIVE_ARM = "mixed_performance_lattice"
DEFAULT_EXPORT_STUDIO_ARM = "p621c_surgical_alt_proposals"

# Phase 10.3 (`H1_pure_dedup + H4_max_marginal`) sealed as historical prospective challenger arms.
OPTIONAL_PHASE103_ARM_NAMES: tuple[str, ...] = (
    "p103_dedup_max_marginal",
    "anchor_free_p103_dedup_max_marginal",
)

# Phase 10.4 (`eta_coh_nonbase = 0.14`, `coh_tol_ms = 25` anchor-free coherent non-base lineage seam
# coupling) sealed as historical prospective challenger arms.
OPTIONAL_PHASE104_ARM_NAMES: tuple[str, ...] = (
    "p104_anchorfree_lineage_coherence",
    "anchor_free_p104_anchorfree_lineage_coherence",
)

# Phase 10.5 (`c0_ac_mult = 0.50`, `eta_c0_pen = 0.035` zero-encoder heuristic prior & MBR multiplicity
# damping + `eta_coh_nonbase = 0.14`, `coh_tol_ms = 25` anchor-free seam coherence; `8/8` retrospective
# gate qualified) sealed as fixed-transcript prospective arms and supplying fine Stream-0 word timing
# to the promoted `"mixed_performance_lattice"` frontier arm.
OPTIONAL_PHASE105_ARM_NAMES: tuple[str, ...] = (
    "p105_zero_encoder_damping",
    "anchor_free_p105_zero_encoder_damping",
)

# Phase 11.3 (`L2_v1_dpFix_a50 + Phase 11.1 Pillar B`, `8/8` retrospective Subtraction-Gate
# survivor) sealed as prospective challenger arms without changing `FRONTIER_PROSPECTIVE_ARM`.
OPTIONAL_PHASE113_ARM_NAMES: tuple[str, ...] = (
    "p113_symmetric_backbone",
    "anchor_free_p113_symmetric_backbone",
)

# Phase 11.0 unified pre-alignment Stream-0 + Stream-1 mixed performance lattice + Phase 10.5 fine
# word-level timing, promoted to `FRONTIER_PROSPECTIVE_ARM` after prospective Batch #21+ ear-check on
# *Alvvays — Bored in Bristol*.
OPTIONAL_MIXED_PERFORMANCE_LATTICE_ARM_NAMES: tuple[str, ...] = ("mixed_performance_lattice",)

BASE_FROZEN_ARM_NAMES: tuple[str, ...] = (
    "cold",
    "anchored",
    "phase54_baseline",
    "cohere_nano_10ms_raw",
    "p1b_audio_parity",
    "full_p2",
    "selective_p2",
    "p1b_plus_p3",
    "full_p2_plus_p3",
    "selective_p2_plus_p3",
    "p1b_plus_p3_plus_p58_dual_lane",
    "selective_p2_plus_p3_plus_p58_dual_lane",
    "p59_production_review_only",
    "p59_auto_guarded",
    "p621a_hardened_onsets",
    "p621ab_experimental_releases",
    "p621c_surgical_alt_proposals",
    "p72a_guarded_phrase_alts",
    "p72b_choir_raw_vocal_rescue",
    "p72ab_combined_rescue",
    "p72ab_plus_p82a_seams",
    "p72ab_plus_p82b_releases",
    "p72ab_plus_p82ab_combined",
    "p72ab_plus_p92_learned",
    "p72ab_plus_p93_sequence",
    "p95_endpoint_chooser",
    "p96_acoustic_stem_chooser",
    "p97_joint_span_seam_viterbi",
    "p98_clean_evidence_viterbi",
    "p99_connected_phrase_optimizer",
    "p101_mbr_lattice",
    "phase60_selector_only",
    "phase60_plus_p59_production",
    "anchor_free_phase54_baseline",
    "anchor_free_p1b",
    "anchor_free_full_p2",
    "anchor_free_selective_p2",
    "anchor_free_p1b_plus_p3",
    "anchor_free_selective_p2_plus_p3",
    "anchor_free_p1b_plus_p3_plus_p58_dual_lane",
    "anchor_free_selective_p2_plus_p3_plus_p58_dual_lane",
    "anchor_free_p59_production_review_only",
    "anchor_free_p59_auto_guarded",
    "anchor_free_p621a_hardened_onsets",
    "anchor_free_p621ab_experimental_releases",
    "anchor_free_p621c_surgical_alt_proposals",
    "anchor_free_p72ab_combined_rescue",
    "anchor_free_p72ab_plus_p82ab_combined",
    "anchor_free_p101_mbr_lattice",
    "anchor_free_phase60_selector_only",
    "anchor_free_phase60_plus_p59_production",
)


def _known_frozen_arm_names() -> frozenset[str]:
    return frozenset(
        (
            *BASE_FROZEN_ARM_NAMES,
            *OPTIONAL_PHASE103_ARM_NAMES,
            *OPTIONAL_PHASE104_ARM_NAMES,
            *OPTIONAL_PHASE105_ARM_NAMES,
            *OPTIONAL_PHASE113_ARM_NAMES,
            *OPTIONAL_MIXED_PERFORMANCE_LATTICE_ARM_NAMES,
        )
    )


def resolve_export_studio_arm(export_studio_arm: str) -> str:
    """Resolve `'frontier'` -> `FRONTIER_PROSPECTIVE_ARM` and fail closed BEFORE GPU runs."""
    from deepcuts.errors import DeepcutsError

    raw = str(export_studio_arm or "").strip()
    if not raw:
        raise DeepcutsError("export_studio_arm must be a non-empty arm name (or 'frontier').")
    resolved = FRONTIER_PROSPECTIVE_ARM if raw == "frontier" else raw
    known = _known_frozen_arm_names()
    if resolved not in known:
        raise DeepcutsError(
            f"Unknown export_studio_arm {export_studio_arm!r} (resolved={resolved!r}); "
            f"expected 'frontier' or one of {sorted(known)}"
        )
    return resolved


def _load_and_run_optional_phase103_arms(
    *,
    repo_root: Path,
    song_root: Path,
    p82ab_lines: list,
    af_p82ab_lines: list,
    full_nano_lines: list,
    asr_doc: dict[str, object] | None,
    sel_wins: list[dict[str, object]],
    af_sel_wins: list[dict[str, object]],
    prof: object,
    lines_621a: list,
    af_lines_621a: list,
    lines_72ab: list,
    af_lines_72ab: list,
    cold_lines: list,
    anchored_lines: list | None,
    has_machine_anchors: bool,
    lead_levels_db: list[float] | None,
    backing_levels_db: list[float] | None,
    stem_frame_s: float,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, object], dict[str, object]]:
    """Load and execute sealed Phase 10.3 experimental challenger arms (`p103_dedup_max_marginal`
    + `anchor_free_p103_dedup_max_marginal`) without changing `FRONTIER_PROSPECTIVE_ARM`.
    """
    from deepcuts.dual_lane import count_dual_lane_overlaps
    from deepcuts.errors import DeepcutsError
    from deepcuts.phase103_dedup_max_marginal import (
        FrozenPhase103DedupMaxMarginalBundle,
        compute_phase103_dedup_max_marginal_code_sha256,
        run_canonical_phase103_dedup_max_marginal,
    )

    p103_path = repo_root / "evals" / "models" / "phase103_dedup_max_marginal_frozen.json"
    p103_bundle, p103_bundle_sha = _load_frozen_bundle_cached(
        FrozenPhase103DedupMaxMarginalBundle.load,
        p103_path,
        compute_phase103_dedup_max_marginal_code_sha256,
        verify_code_sha=True,
    )
    p103_arm = run_canonical_phase103_dedup_max_marginal(
        p82ab_lines,
        full_nano_lines,
        asr_doc,
        sel_wins,
        prof,
        p103_bundle,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(p103_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Phase 10.3 challenger arm with overlapping timings.")

    af_p103_arm = run_canonical_phase103_dedup_max_marginal(
        af_p82ab_lines,
        full_nano_lines,
        asr_doc,
        af_sel_wins,
        prof,
        p103_bundle,
        lines_621a=af_lines_621a,
        lines_72ab=af_lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=None,
        has_machine_anchors=False,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(af_p103_arm.lines) != (0, 0):
        raise DeepcutsError(
            "Invalid Anchor-Free Phase 10.3 challenger arm with overlapping timings."
        )

    extra_arms = {
        "p103_dedup_max_marginal": _lines_dump(p103_arm.lines),
        "anchor_free_p103_dedup_max_marginal": _lines_dump(af_p103_arm.lines),
    }
    extra_provenance: dict[str, object] = {
        "phase103_dedup_max_marginal_bundle_sha256": p103_bundle_sha,
        "phase103_code_sha256": p103_bundle.phase103_code_sha256,
        "phase103_challenger_governance": {
            "promoted_to_frontier": bool(p103_bundle.promoted_to_frontier),
            "status": str(p103_bundle.promotion_status),
            "failed_promotion_clause": str(p103_bundle.failed_promotion_clause),
            "post_outer_oof_audit_ablation": bool(p103_bundle.post_outer_oof_audit_ablation),
            "requires_fresh_prospective_batch_21_plus": bool(
                p103_bundle.requires_fresh_prospective_batch_21_plus
            ),
        },
    }
    extra_telemetry: dict[str, object] = {
        "p103_changed_words_count": p103_arm.changed_words_count,
        "p103_changed_starts_count": p103_arm.changed_starts_count,
        "p103_changed_ends_count": p103_arm.changed_ends_count,
        "anchor_free_p103_changed_words_count": af_p103_arm.changed_words_count,
        "anchor_free_p103_changed_starts_count": af_p103_arm.changed_starts_count,
        "anchor_free_p103_changed_ends_count": af_p103_arm.changed_ends_count,
    }
    return (extra_arms, extra_provenance, extra_telemetry)


def _load_and_run_optional_phase104_arms(
    *,
    repo_root: Path,
    song_root: Path,
    p82ab_lines: list,
    af_p82ab_lines: list,
    full_nano_lines: list,
    asr_doc: dict[str, object] | None,
    sel_wins: list[dict[str, object]],
    af_sel_wins: list[dict[str, object]],
    prof: object,
    lines_621a: list,
    af_lines_621a: list,
    lines_72ab: list,
    af_lines_72ab: list,
    cold_lines: list,
    anchored_lines: list | None,
    has_machine_anchors: bool,
    lead_levels_db: list[float] | None,
    backing_levels_db: list[float] | None,
    stem_frame_s: float,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, object], dict[str, object]]:
    """Load and execute sealed Phase 10.4 experimental challenger arms
    (`p104_anchorfree_lineage_coherence` + `anchor_free_p104_anchorfree_lineage_coherence`)
    without changing `FRONTIER_PROSPECTIVE_ARM`.
    """
    from deepcuts.dual_lane import count_dual_lane_overlaps
    from deepcuts.errors import DeepcutsError
    from deepcuts.phase104_anchorfree_lineage_coherence import (
        FrozenPhase104LineageCoherenceBundle,
        compute_phase104_lineage_coherence_code_sha256,
        run_canonical_phase104_lineage_coherence,
    )

    p104_path = repo_root / "evals" / "models" / "phase104_anchorfree_lineage_coherence_frozen.json"
    p104_bundle, p104_bundle_sha = _load_frozen_bundle_cached(
        FrozenPhase104LineageCoherenceBundle.load,
        p104_path,
        compute_phase104_lineage_coherence_code_sha256,
        verify_code_sha=True,
    )
    p104_arm = run_canonical_phase104_lineage_coherence(
        p82ab_lines,
        full_nano_lines,
        asr_doc,
        sel_wins,
        prof,
        p104_bundle,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(p104_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Phase 10.4 challenger arm with overlapping timings.")

    af_p104_arm = run_canonical_phase104_lineage_coherence(
        af_p82ab_lines,
        full_nano_lines,
        asr_doc,
        af_sel_wins,
        prof,
        p104_bundle,
        lines_621a=af_lines_621a,
        lines_72ab=af_lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=None,
        has_machine_anchors=False,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(af_p104_arm.lines) != (0, 0):
        raise DeepcutsError(
            "Invalid Anchor-Free Phase 10.4 challenger arm with overlapping timings."
        )

    extra_arms = {
        "p104_anchorfree_lineage_coherence": _lines_dump(p104_arm.lines),
        "anchor_free_p104_anchorfree_lineage_coherence": _lines_dump(af_p104_arm.lines),
    }
    extra_provenance: dict[str, object] = {
        "phase104_anchorfree_lineage_coherence_bundle_sha256": p104_bundle_sha,
        "phase104_code_sha256": p104_bundle.phase104_code_sha256,
        "phase104_challenger_governance": {
            "promoted_to_frontier": bool(p104_bundle.promoted_to_frontier),
            "status": str(p104_bundle.promotion_status),
            "failed_promotion_clause": str(p104_bundle.failed_promotion_clause),
            "post_outer_oof_audit_ablation": bool(p104_bundle.post_outer_oof_audit_ablation),
            "requires_fresh_prospective_batch_21_plus": bool(
                p104_bundle.requires_fresh_prospective_batch_21_plus
            ),
            "eta_coh_nonbase": float(p104_bundle.eta_coh_nonbase),
            "coh_tol_ms": int(p104_bundle.coh_tol_ms),
        },
    }
    extra_telemetry: dict[str, object] = {
        "p104_changed_words_count": p104_arm.changed_words_count,
        "p104_changed_starts_count": p104_arm.changed_starts_count,
        "p104_changed_ends_count": p104_arm.changed_ends_count,
        "anchor_free_p104_changed_words_count": af_p104_arm.changed_words_count,
        "anchor_free_p104_changed_starts_count": af_p104_arm.changed_starts_count,
        "anchor_free_p104_changed_ends_count": af_p104_arm.changed_ends_count,
    }
    return (extra_arms, extra_provenance, extra_telemetry)


def _load_and_run_optional_phase105_arms(
    *,
    repo_root: Path,
    song_root: Path,
    p82ab_lines: list,
    af_p82ab_lines: list,
    full_nano_lines: list,
    asr_doc: dict[str, object] | None,
    sel_wins: list[dict[str, object]],
    af_sel_wins: list[dict[str, object]],
    prof: object,
    lines_621a: list,
    af_lines_621a: list,
    lines_72ab: list,
    af_lines_72ab: list,
    cold_lines: list,
    anchored_lines: list | None,
    has_machine_anchors: bool,
    lead_levels_db: list[float] | None,
    backing_levels_db: list[float] | None,
    stem_frame_s: float,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, object], dict[str, object]]:
    """Load and execute sealed Phase 10.5 `8/8`-retrospective-qualified challenger arms
    (`p105_zero_encoder_damping` + `anchor_free_p105_zero_encoder_damping`) without changing
    `FRONTIER_PROSPECTIVE_ARM`.
    """
    from deepcuts.dual_lane import count_dual_lane_overlaps
    from deepcuts.errors import DeepcutsError
    from deepcuts.phase105_zero_encoder_damping import (
        FrozenPhase105ZeroEncoderDampingBundle,
        compute_phase105_zero_encoder_damping_code_sha256,
        run_canonical_phase105_zero_encoder_damping,
    )

    p105_path = repo_root / "evals" / "models" / "phase105_zero_encoder_damping_frozen.json"
    p105_bundle, p105_bundle_sha = _load_frozen_bundle_cached(
        FrozenPhase105ZeroEncoderDampingBundle.load,
        p105_path,
        compute_phase105_zero_encoder_damping_code_sha256,
        verify_code_sha=True,
    )
    p105_arm = run_canonical_phase105_zero_encoder_damping(
        p82ab_lines,
        full_nano_lines,
        asr_doc,
        sel_wins,
        prof,
        p105_bundle,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(p105_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Phase 10.5 challenger arm with overlapping timings.")

    af_p105_arm = run_canonical_phase105_zero_encoder_damping(
        af_p82ab_lines,
        full_nano_lines,
        asr_doc,
        af_sel_wins,
        prof,
        p105_bundle,
        lines_621a=af_lines_621a,
        lines_72ab=af_lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=None,
        has_machine_anchors=False,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(af_p105_arm.lines) != (0, 0):
        raise DeepcutsError(
            "Invalid Anchor-Free Phase 10.5 challenger arm with overlapping timings."
        )

    extra_arms = {
        "p105_zero_encoder_damping": _lines_dump(p105_arm.lines),
        "anchor_free_p105_zero_encoder_damping": _lines_dump(af_p105_arm.lines),
    }
    extra_provenance: dict[str, object] = {
        "phase105_zero_encoder_damping_bundle_sha256": p105_bundle_sha,
        "phase105_code_sha256": p105_bundle.phase105_code_sha256,
        "phase105_challenger_governance": {
            "retrospective_clauses_passed": int(p105_bundle.retrospective_clauses_passed),
            "retrospective_clauses_total": int(p105_bundle.retrospective_clauses_total),
            "promoted_to_frontier": bool(p105_bundle.promoted_to_frontier),
            "status": str(p105_bundle.promotion_status),
            "failed_promotion_clause": str(p105_bundle.failed_promotion_clause),
            "post_outer_oof_audit_ablation": bool(p105_bundle.post_outer_oof_audit_ablation),
            "requires_fresh_prospective_batch_21_plus": bool(
                p105_bundle.requires_fresh_prospective_batch_21_plus
            ),
            "eta_coh_nonbase": float(p105_bundle.eta_coh_nonbase),
            "coh_tol_ms": int(p105_bundle.coh_tol_ms),
            "c0_ac_mult": float(p105_bundle.c0_ac_mult),
            "eta_c0_pen": float(p105_bundle.eta_c0_pen),
        },
    }
    extra_telemetry: dict[str, object] = {
        "p105_changed_words_count": p105_arm.changed_words_count,
        "p105_changed_starts_count": p105_arm.changed_starts_count,
        "p105_changed_ends_count": p105_arm.changed_ends_count,
        "anchor_free_p105_changed_words_count": af_p105_arm.changed_words_count,
        "anchor_free_p105_changed_starts_count": af_p105_arm.changed_starts_count,
        "anchor_free_p105_changed_ends_count": af_p105_arm.changed_ends_count,
    }
    return (extra_arms, extra_provenance, extra_telemetry)


def _load_and_run_optional_phase113_arms(
    *,
    repo_root: Path,
    song_root: Path,
    p82ab_lines: list,
    af_p82ab_lines: list,
    full_nano_lines: list,
    asr_doc: dict[str, object] | None,
    sel_wins: list[dict[str, object]],
    af_sel_wins: list[dict[str, object]],
    prof: object,
    lines_621a: list,
    af_lines_621a: list,
    lines_72ab: list,
    af_lines_72ab: list,
    cold_lines: list,
    anchored_lines: list | None,
    has_machine_anchors: bool,
    lead_levels_db: list[float] | None,
    backing_levels_db: list[float] | None,
    stem_frame_s: float,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, object], dict[str, object]]:
    """Load and execute sealed Phase 11.3 `8/8`-retrospective-qualified challenger arms
    (`p113_symmetric_backbone` + `anchor_free_p113_symmetric_backbone`) without changing
    `FRONTIER_PROSPECTIVE_ARM`.
    """
    from deepcuts.dual_lane import count_dual_lane_overlaps
    from deepcuts.errors import DeepcutsError
    from deepcuts.phase105_zero_encoder_damping import (
        FrozenPhase105ZeroEncoderDampingBundle,
        compute_phase105_zero_encoder_damping_code_sha256,
    )
    from deepcuts.phase113_symmetric_backbone import (
        FrozenPhase113SymmetricBackboneBundle,
        compute_phase113_symmetric_backbone_code_sha256,
        compute_phase113_transitive_code_sha256,
        run_canonical_phase113_symmetric_backbone,
    )

    p105_path = repo_root / "evals" / "models" / "phase105_zero_encoder_damping_frozen.json"
    p105_bundle, _ = _load_frozen_bundle_cached(
        FrozenPhase105ZeroEncoderDampingBundle.load,
        p105_path,
        compute_phase105_zero_encoder_damping_code_sha256,
        verify_code_sha=True,
    )
    p113_path = repo_root / "evals" / "models" / "phase113_symmetric_backbone_frozen.json"
    p113_bundle, p113_bundle_sha = _load_frozen_bundle_cached(
        FrozenPhase113SymmetricBackboneBundle.load,
        p113_path,
        compute_phase113_symmetric_backbone_code_sha256,
        verify_code_sha=True,
    )
    p113_arm = run_canonical_phase113_symmetric_backbone(
        p82ab_lines,
        full_nano_lines,
        asr_doc,
        sel_wins,
        prof,
        p105_bundle,
        p113_bundle,
        lines_621a=lines_621a,
        lines_72ab=lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=anchored_lines,
        has_machine_anchors=has_machine_anchors,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(p113_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Phase 11.3 challenger arm with overlapping timings.")

    af_p113_arm = run_canonical_phase113_symmetric_backbone(
        af_p82ab_lines,
        full_nano_lines,
        asr_doc,
        af_sel_wins,
        prof,
        p105_bundle,
        p113_bundle,
        lines_621a=af_lines_621a,
        lines_72ab=af_lines_72ab,
        cold_lines=cold_lines,
        anchored_lines=None,
        has_machine_anchors=False,
        lead_levels_db=lead_levels_db,
        backing_levels_db=backing_levels_db,
        stem_frame_s=stem_frame_s,
        song_dir_root=song_root,
    )
    if count_dual_lane_overlaps(af_p113_arm.lines) != (0, 0):
        raise DeepcutsError(
            "Invalid Anchor-Free Phase 11.3 challenger arm with overlapping timings."
        )

    extra_arms = {
        "p113_symmetric_backbone": _lines_dump(p113_arm.lines),
        "anchor_free_p113_symmetric_backbone": _lines_dump(af_p113_arm.lines),
    }
    extra_provenance: dict[str, object] = {
        "phase113_symmetric_backbone_bundle_sha256": p113_bundle_sha,
        "phase113_code_sha256": p113_bundle.phase113_code_sha256,
        "phase113_transitive_code_sha256": compute_phase113_transitive_code_sha256(),
        "phase113_challenger_governance": {
            "promoted_arm": str(p113_bundle.promoted_arm),
            "status": str(p113_bundle.promotion_status),
            "config": p113_bundle.config.to_json_dict(),
        },
    }
    extra_telemetry: dict[str, object] = {
        "p113_changed_words_count": p113_arm.changed_words_count,
        "p113_changed_starts_count": p113_arm.changed_starts_count,
        "p113_changed_ends_count": p113_arm.changed_ends_count,
        "p113_pillar_b_edits_count": p113_arm.pillar_b_edits_count,
        "anchor_free_p113_changed_words_count": af_p113_arm.changed_words_count,
        "anchor_free_p113_changed_starts_count": af_p113_arm.changed_starts_count,
        "anchor_free_p113_changed_ends_count": af_p113_arm.changed_ends_count,
        "anchor_free_p113_pillar_b_edits_count": af_p113_arm.pillar_b_edits_count,
    }
    return (extra_arms, extra_provenance, extra_telemetry)


def _match_zero_mutation_stream0_coords(
    official_lines: list,
    mpl_res: object,
    p105_lines: list,
) -> list[list[tuple[int, int]]] | None:
    """Return per-Stream-0-line `(orig_line_idx, orig_word_idx)` coordinates into `p105_lines`
    when resolved Stream-0 word tokens match raw input Stream-0 tokens (`0` lexical mutations),
    or `None` when Stream-0 mutated tokens (mondegreen fix, elision, pulse change, vocable/T6 insert).
    """
    from deepcuts.mixed_performance_lattice import _infer_unquoted_balanced_paren_mask
    from deepcuts.transcript_lattice_eval import normalize_strict_token

    if len(p105_lines) != len(official_lines):
        return None
    if any(
        len(p105_lines[i].words) != len(official_lines[i].words) for i in range(len(official_lines))
    ):
        return None
    s0_res = mpl_res.stream0_resolution  # type: ignore[attr-defined]
    if len(s0_res.edits) > 0:
        return None
    if any(rec.reason != "phantom_echo" for rec in s0_res.elided_provenance):
        return None
    if len(mpl_res.uncovered_lexical_lines) > 0:  # type: ignore[attr-defined]
        return None

    paren_mask = _infer_unquoted_balanced_paren_mask(official_lines)
    raw_s0_line_coords: list[list[tuple[int, int]]] = []
    for orig_li, ln in enumerate(official_lines):
        coords = [
            (orig_li, wi)
            for wi, w in enumerate(ln.words)
            if not paren_mask[orig_li][wi]
            and getattr(w, "acoustic_lane", None) not in (1, "1", "backing")
            and getattr(w, "role", None) != "backing"
        ]
        if coords:
            raw_s0_line_coords.append(coords)

    s0_lines = mpl_res.stream0_lines  # type: ignore[attr-defined]
    if len(raw_s0_line_coords) != len(s0_lines):
        return None
    for coords, res_ln in zip(raw_s0_line_coords, s0_lines, strict=True):
        if len(coords) != len(res_ln.words):
            return None
        raw_norm = [normalize_strict_token(official_lines[li].words[wi].text) for li, wi in coords]
        res_norm = [normalize_strict_token(w.text) for w in res_ln.words]
        if raw_norm != res_norm:
            return None
    return raw_s0_line_coords


def _restore_stream0_review_alts_after_sanitize(
    orig_s0_lines: list,
    clean_s0_lines: list,
) -> list:
    if len(orig_s0_lines) != len(clean_s0_lines):
        return clean_s0_lines
    restored = []
    for orig_ln, clean_ln in zip(orig_s0_lines, clean_s0_lines, strict=True):
        if (
            orig_ln.review_alt_words is not None
            and len(orig_ln.review_alt_words) == len(clean_ln.words)
            and [w.text for w in orig_ln.words] == [w.text for w in clean_ln.words]
        ):
            tagged_alts = [
                aw.model_copy(update={"role": "lead", "acoustic_lane": 0})
                for aw in orig_ln.review_alt_words
            ]
            clean_ln = clean_ln.model_copy(update={"review_alt_words": tagged_alts})
        elif clean_ln.review_alt_words is None and clean_ln.review_reason in (
            "NANO PHRASE ALT",
            "INTRA-PHRASE ALT",
        ):
            clean_ln = clean_ln.model_copy(
                update={
                    "review_uncertain": False,
                    "review_reason": None,
                    "review_disagreement_ms": None,
                }
            )
        restored.append(clean_ln)
    return restored


def _realign_mutated_stream0_with_phase105(
    *,
    mpl_res: object,
    song_root: Path,
    cfg: Config | None,
    has_machine_anchors: bool,
    lyrics_source: str,
    align_fn: object | None,
    cohere_runner: object | None,
    modal_app: object | None,
    modal_cohere_worker_cls: object | None,
) -> list:
    """Run isolated `Pipeline` fine alignment (`Selector + 6.2.1 + Phase 10.5`, `use_mixed_performance_lattice=False`)
    on mutated Stream-0 lines inside a temporary workspace without touching sealed artifacts in `song_root`.
    """
    import os
    import tempfile

    import deepcuts.pipeline as pipe_mod
    from deepcuts.config import load_config
    from deepcuts.models import Lyrics, StemSet
    from deepcuts.pipeline import Pipeline
    from deepcuts.workspace import SongDir

    s0_untimed = mpl_res.to_untimed_pre_alignment_lines(  # type: ignore[attr-defined]
        include_stream1=False,
        preserve_anchors=has_machine_anchors,
    )
    if not s0_untimed:
        return []

    src_sd = SongDir(song_root)
    src_meta = src_sd.load_meta()
    src_stems = src_sd.load_stems()

    eff_runner = cohere_runner
    if eff_runner is None and modal_app is not None and modal_cohere_worker_cls is not None:

        class _ModalCohereAdapter:
            def run_full_songs(self, reqs: list[dict[str, object]]) -> list[dict[str, object]]:
                with modal_app.run():  # type: ignore[attr-defined]
                    worker = modal_cohere_worker_cls()  # type: ignore[operator]
                    return list(worker.run_full_songs.remote(reqs))

            def run_forced_windows(
                self, win_specs: list[dict[str, object]]
            ) -> list[dict[str, object]]:
                with modal_app.run():  # type: ignore[attr-defined]
                    worker = modal_cohere_worker_cls()  # type: ignore[operator]
                    return list(worker.run_forced_windows.remote(win_specs))

        eff_runner = _ModalCohereAdapter()

    s0_cfg = cfg.model_copy(deep=True) if cfg is not None else load_config()
    s0_cfg.render.video = False
    s0_cfg.singer_attribution.enabled = False
    s0_cfg.align.use_selector = True
    s0_cfg.align.use_phase621_production_recipe = True
    s0_cfg.align.use_phase105_zero_encoder_damping = True
    s0_cfg.align.use_phase113_symmetric_backbone = False
    s0_cfg.align.use_mixed_performance_lattice = False
    s0_cfg.align.use_phase101_mbr_lattice = False
    s0_cfg.align.use_phase103_dedup_max_marginal = False
    s0_cfg.align.use_phase104_lineage_coherence = False
    s0_cfg.align.reconcile_uncovered_lead_vocals = False

    with tempfile.TemporaryDirectory(prefix="deepcuts_mpl_s0_") as td:
        tmp_sd = SongDir(Path(td) / src_sd.name).create()
        tmp_sd.save_meta(src_meta.model_copy(deep=True))
        stem_sources: dict[str, tuple[str, Path | None]] = {
            "vocals": ("vocals.wav", src_stems.vocals),
            "instrumental": ("instrumental.wav", src_stems.instrumental),
            "karaoke": ("karaoke.wav", src_stems.karaoke),
            "lead": ("lead.wav", src_stems.lead),
            "backing": ("backing.wav", src_stems.backing),
        }
        staged_rel: dict[str, str | None] = {}
        for field_key, (stem_filename, stem_attr_path) in stem_sources.items():
            cand_src = (
                Path(stem_attr_path)
                if (stem_attr_path is not None and Path(stem_attr_path).is_file())
                else (src_sd.stems_dir / stem_filename)
            )
            if cand_src.is_file():
                dst_wav = tmp_sd.stems_dir / stem_filename
                try:
                    os.symlink(cand_src.resolve(), dst_wav)
                except OSError:
                    shutil.copyfile(cand_src, dst_wav)
                staged_rel[field_key] = f"stems/{stem_filename}"
            else:
                staged_rel[field_key] = None

        tmp_stems = StemSet(
            vocals=tmp_sd.stems_dir / "vocals.wav",
            instrumental=tmp_sd.stems_dir / "instrumental.wav",
            karaoke=tmp_sd.stems_dir / "karaoke.wav",
            lead=(tmp_sd.stems_dir / "lead.wav") if staged_rel["lead"] else None,
            backing=(tmp_sd.stems_dir / "backing.wav") if staged_rel["backing"] else None,
            backend=src_stems.backend,
            models=list(src_stems.models),
        )
        tmp_sd.stems_path.write_text(
            json.dumps(
                {
                    "vocals": staged_rel["vocals"] or "stems/vocals.wav",
                    "instrumental": staged_rel["instrumental"] or "stems/instrumental.wav",
                    "karaoke": staged_rel["karaoke"] or "stems/karaoke.wav",
                    "lead": staged_rel["lead"],
                    "backing": staged_rel["backing"],
                    "backend": src_stems.backend,
                    "models": list(src_stems.models),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        is_synced = bool(has_machine_anchors and all(ln.anchor is not None for ln in s0_untimed))
        if is_synced:
            lrc_rows = []
            for ln in s0_untimed:
                anc = float(ln.anchor or 0.0)
                mm = int(anc // 60)
                ss = anc - 60 * mm
                lrc_rows.append(f"[{mm:02d}:{ss:05.2f}] {ln.text}")
            tmp_lyr_path = tmp_sd.write_lyrics("\n".join(lrc_rows) + "\n", "lrc", lyrics_source)
        else:
            txt_rows = [ln.text for ln in s0_untimed]
            tmp_lyr_path = tmp_sd.write_lyrics("\n".join(txt_rows) + "\n", "txt", lyrics_source)

        s0_lyrics = Lyrics(
            lines=s0_untimed,
            source=lyrics_source,
            synced=is_synced,
            path=tmp_lyr_path,
        )

        orig_run_alignment = pipe_mod.run_alignment
        try:
            if callable(align_fn):
                pipe_mod.run_alignment = align_fn  # type: ignore[assignment]
            s0_aln = Pipeline(
                s0_cfg,
                force=("align",),
                cohere_runner=eff_runner,
            ).align(tmp_sd, s0_lyrics, tmp_stems)
        finally:
            pipe_mod.run_alignment = orig_run_alignment

        return list(s0_aln.lines)


def _load_and_run_optional_mixed_performance_lattice_arm(
    *,
    official_lines: list,
    vocals_prof: object,
    lead_prof: object | None,
    backing_prof: object | None,
    asr_doc: dict[str, object] | None,
    p105_lines: list | None = None,
    p621c_lines: list | None = None,
    song_root: Path | None = None,
    cfg: Config | None = None,
    has_machine_anchors: bool = False,
    lyrics_source: str = "official",
    align_fn: object | None = None,
    cohere_runner: object | None = None,
    modal_app: object | None = None,
    modal_cohere_worker_cls: object | None = None,
) -> tuple[
    dict[str, list[dict[str, object]]],
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    """Execute the promoted unified Stream-0 + Stream-1 mixed performance lattice frontier arm
    (`"mixed_performance_lattice"`) with fine word-level `Phase 10.5` (`p105_zero_encoder_damping`)
    Stream-0 timing and `backing.wav`-timed Stream-1 lines (`(0, 0)` intra-lane overlaps).
    """
    from deepcuts.errors import DeepcutsError
    from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
    from deepcuts.mixed_performance_lattice import (
        _resolve_track_duration_s,
        _sanitize_explicit_lane_lines,
        compute_mixed_performance_lattice_code_sha256,
        resolve_mixed_performance_lattice,
    )
    from deepcuts.models import Line
    from deepcuts.workspace import SongDir

    mpl_res = resolve_mixed_performance_lattice(
        official_lines,
        vocals_prof=vocals_prof,
        lead_prof=lead_prof,
        backing_prof=backing_prof,
        asr_chunks=asr_doc,  # type: ignore[arg-type]
    )

    p105_models: list[Line] | None = None
    if p105_lines is not None:
        p105_models = [
            ln.model_copy(deep=True) if isinstance(ln, Line) else Line.model_validate(ln)
            for ln in p105_lines
        ]
    p621c_models: list[Line] | None = None
    if p621c_lines is not None:
        p621c_models = [
            ln.model_copy(deep=True) if isinstance(ln, Line) else Line.model_validate(ln)
            for ln in p621c_lines
        ]

    if p105_models is None:
        final_mpl_lines = mpl_res.lines
        timing_source = "lattice_scaffold_only"
    else:
        coords_by_s0_line = _match_zero_mutation_stream0_coords(
            official_lines, mpl_res, p105_models
        )
        if coords_by_s0_line is not None:
            timing_source = "p105_zero_encoder_damping_transfer"
            s0_fine_lines: list[Line] = []
            for coords, res_ln in zip(coords_by_s0_line, mpl_res.stream0_lines, strict=True):
                transferred_words = []
                for (orig_li, orig_wi), res_w in zip(coords, res_ln.words, strict=True):
                    pw = p105_models[orig_li].words[orig_wi]
                    transferred_words.append(
                        res_w.model_copy(
                            update={
                                "start": pw.start,
                                "end": pw.end,
                                "confidence": pw.confidence,
                                "curve": pw.curve,
                                "provenance": pw.provenance,
                                "onset_entropy": pw.onset_entropy,
                                "onset_prob_100ms": pw.onset_prob_100ms,
                                "onset_margin": pw.onset_margin,
                                "role": "lead",
                                "acoustic_lane": 0,
                            }
                        )
                    )
                orig_li0 = coords[0][0]
                p105_ln = p105_models[orig_li0]
                rev_uncertain = None
                rev_reason = None
                rev_disagree = None
                rev_alts = None
                if all(li == orig_li0 for li, _ in coords) and len(coords) == len(p105_ln.words):
                    rev_uncertain = p105_ln.review_uncertain
                    rev_reason = p105_ln.review_reason
                    rev_disagree = p105_ln.review_disagreement_ms
                    if p105_ln.review_alt_words is not None and len(
                        p105_ln.review_alt_words
                    ) == len(coords):
                        rev_alts = [
                            aw.model_copy(update={"role": "lead", "acoustic_lane": 0})
                            for aw in p105_ln.review_alt_words
                        ]
                    elif (
                        p621c_models is not None
                        and orig_li0 < len(p621c_models)
                        and p621c_models[orig_li0].review_reason == "INTRA-PHRASE ALT"
                        and p621c_models[orig_li0].review_alt_words is not None
                        and len(p621c_models[orig_li0].review_alt_words) == len(coords)
                    ):
                        rev_uncertain = p621c_models[orig_li0].review_uncertain
                        rev_reason = p621c_models[orig_li0].review_reason
                        rev_disagree = p621c_models[orig_li0].review_disagreement_ms
                        rev_alts = [
                            aw.model_copy(update={"role": "lead", "acoustic_lane": 0})
                            for aw in p621c_models[orig_li0].review_alt_words  # type: ignore[union-attr]
                        ]
                s0_fine_lines.append(
                    res_ln.model_copy(
                        update={
                            "words": transferred_words,
                            "role": "lead",
                            "review_uncertain": rev_uncertain,
                            "review_reason": rev_reason,
                            "review_disagreement_ms": rev_disagree,
                            "review_alt_words": rev_alts,
                        },
                        deep=True,
                    )
                )
        elif not mpl_res.stream0_lines:
            timing_source = "p105_empty_stream0"
            s0_fine_lines = []
        elif song_root is not None:
            timing_source = "p105_pipeline_realigned_stream0"
            s0_fine_lines = _realign_mutated_stream0_with_phase105(
                mpl_res=mpl_res,
                song_root=song_root,
                cfg=cfg,
                has_machine_anchors=has_machine_anchors,
                lyrics_source=lyrics_source,
                align_fn=align_fn,
                cohere_runner=cohere_runner,
                modal_app=modal_app,
                modal_cohere_worker_cls=modal_cohere_worker_cls,
            )
        else:
            timing_source = "lattice_scaffold_only"
            s0_fine_lines = list(mpl_res.stream0_lines)

        meta_dur = 0.0
        if song_root is not None and (song_root / "meta.json").is_file():
            meta_dur = float(SongDir(song_root).load_meta().duration)
        dur_total = max(
            meta_dur,
            _resolve_track_duration_s(vocals_prof, (s0_fine_lines, mpl_res.stream1_lines)),
        )
        s0_clean = (
            _sanitize_explicit_lane_lines(
                s0_fine_lines,
                lane=0,
                role="lead",
                dur_total=dur_total,
            )
            if s0_fine_lines
            else []
        )
        s0_clean = _restore_stream0_review_alts_after_sanitize(s0_fine_lines, s0_clean)
        s1_clean = _sanitize_explicit_lane_lines(
            mpl_res.stream1_lines,
            lane=1,
            role="backing",
            dur_total=dur_total,
        )
        final_mpl_lines = sorted(
            [*s0_clean, *s1_clean],
            key=lambda ln_obj: (
                float(ln_obj.start) if ln_obj.start is not None else 0.0,
                0 if ln_obj.role != "backing" else 1,
                float(ln_obj.end) if ln_obj.end is not None else 0.0,
            ),
        )

    if _count_explicit_lane_finite_overlaps(final_mpl_lines) != (0, 0):
        raise DeepcutsError(
            "Invalid mixed_performance_lattice frontier arm with intra-lane overlapping timings."
        )

    code_sha = compute_mixed_performance_lattice_code_sha256()
    prov_dict = mpl_res.official_provenance.to_dict()
    extra_arms = {
        "mixed_performance_lattice": _lines_dump(final_mpl_lines),
    }
    extra_provenance: dict[str, object] = {
        "mixed_performance_lattice_code_sha256": code_sha,
        "mixed_performance_lattice_timing_source": timing_source,
        "mixed_performance_lattice_official_provenance": prov_dict,
    }
    extra_telemetry: dict[str, object] = {
        "mixed_performance_lattice_resolved_lines": len(final_mpl_lines),
        "mixed_performance_lattice_resolved_words": int(prov_dict["resolved_word_count"]),
        "mixed_performance_lattice_stream0_edits": len(prov_dict["stream0_edits"]),
        "mixed_performance_lattice_stream1_events": len(prov_dict["recovered_backing_events"]),
        "mixed_performance_lattice_uncovered_t6_events": len(
            prov_dict["admitted_uncovered_events"]
        ),
        "mixed_performance_lattice_elided_records": len(prov_dict["elided_provenance"]),
        "mixed_performance_lattice_timing_source": timing_source,
    }
    return (extra_arms, extra_provenance, extra_telemetry, prov_dict)


def _prepare_exported_studio_lines(
    raw_arm_lines: list,
    reference_p621c_lines: list,
) -> list:
    """Sanitize non-`p621c` exported arm lines for Studio review (`Trap B3` hygiene):
    1. Clear stale `w.curve = None` on any word whose `(start, end)` moved by `> 0.001s`
       relative to `p621c_unapplied.lines` (or whose curve keypoints fall outside `[start, end]`).
    2. Clear `review_uncertain=False`, `review_reason=None`, `review_disagreement_ms=None`,
       `review_alt_words=None` on any line where `review_alt_words` already converged within
       `< 0.160s` max word-onset diff of the exported arm's words.
    """
    import math

    from deepcuts.models import Line
    from deepcuts.transcript_lattice_eval import normalize_strict_token

    ref_models = [
        rln if isinstance(rln, Line) else Line.model_validate(rln) for rln in reference_p621c_lines
    ]
    ref_norms = [[normalize_strict_token(w.text) for w in rln.words] for rln in ref_models]

    out_lines: list[Line] = []
    for li, raw_ln in enumerate(raw_arm_lines):
        ln = (
            raw_ln.model_copy(deep=True)
            if isinstance(raw_ln, Line)
            else Line.model_validate(raw_ln)
        )
        ln_norm = [normalize_strict_token(w.text) for w in ln.words]
        ref_ln: Line | None = None
        if (li < len(ref_models) and ref_norms[li] == ln_norm) or (
            len(ref_models) == len(raw_arm_lines)
            and li < len(ref_models)
            and len(ref_models[li].words) == len(ln.words)
        ):
            ref_ln = ref_models[li]
        else:
            ln_start = (
                float(ln.start)
                if (ln.start is not None and math.isfinite(float(ln.start)))
                else 0.0
            )
            candidates = [
                r_m for r_m, r_n in zip(ref_models, ref_norms, strict=True) if r_n == ln_norm
            ]
            if candidates:
                ref_ln = min(
                    candidates,
                    key=lambda c_ln: abs(
                        (float(c_ln.start) if c_ln.start is not None else 0.0) - ln_start
                    ),
                )

        for wi, w in enumerate(ln.words):
            if w.curve is None:
                continue
            ref_w = ref_ln.words[wi] if (ref_ln is not None and wi < len(ref_ln.words)) else None
            moved = False
            if (
                ref_w is None
                or w.start is None
                or w.end is None
                or ref_w.start is None
                or ref_w.end is None
            ):
                moved = True
            else:
                ws, we = float(w.start), float(w.end)
                rs, re_ = float(ref_w.start), float(ref_w.end)
                if (
                    not (
                        math.isfinite(ws)
                        and math.isfinite(we)
                        and math.isfinite(rs)
                        and math.isfinite(re_)
                    )
                    or abs(ws - rs) > 0.001
                    or abs(we - re_) > 0.001
                    or any(
                        not math.isfinite(float(pt[0]))
                        or float(pt[0]) < ws - 0.001
                        or float(pt[0]) > we + 0.001
                        for pt in w.curve
                    )
                ):
                    moved = True
            if moved:
                w.curve = None

        if (
            ln.review_alt_words is not None
            and len(ln.review_alt_words) == len(ln.words)
            and ln.words
        ):
            onset_diffs: list[float] = []
            valid_starts = True
            for bw, aw in zip(ln.words, ln.review_alt_words, strict=True):
                if (
                    bw.start is None
                    or aw.start is None
                    or not (math.isfinite(float(bw.start)) and math.isfinite(float(aw.start)))
                ):
                    valid_starts = False
                    break
                onset_diffs.append(abs(float(bw.start) - float(aw.start)))
            if valid_starts and onset_diffs:
                max_onset_diff_s = max(onset_diffs)
                if max_onset_diff_s < 0.160:
                    ln.review_uncertain = False
                    ln.review_reason = None
                    ln.review_disagreement_ms = None
                    ln.review_alt_words = None
                else:
                    ln.review_disagreement_ms = round(max_onset_diff_s * 1000.0, 1)

        out_lines.append(ln)
    return out_lines


def _build_freeze_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute and seal a prospective unseen-artist blind freeze (no overwrites)."
    )
    parser.add_argument(
        "song_dir",
        type=Path,
        help="Path to the fresh, unverified song workspace directory.",
    )
    parser.add_argument(
        "out_freeze_path",
        type=Path,
        help="Destination path for the new blind-freeze JSON (must not exist).",
    )
    parser.add_argument(
        "--export-arm",
        default=DEFAULT_EXPORT_STUDIO_ARM,
        help=(
            f"Frozen arm to export to alignment.json & studio_room.json "
            f"(default: {DEFAULT_EXPORT_STUDIO_ARM!r}; pass 'frontier' for {FRONTIER_PROSPECTIVE_ARM!r})."
        ),
    )
    return parser


def parse_freeze_cli_options(argv: list[str] | None = None) -> tuple[Path, Path, str]:
    """Parse `song_dir`, `out_freeze_path`, and `--export-arm` with zero default target paths."""
    ns = _build_freeze_cli_parser().parse_args(argv)
    return (ns.song_dir, ns.out_freeze_path, str(ns.export_arm))


def parse_freeze_cli_args(argv: list[str] | None = None) -> tuple[Path, Path]:
    """Require explicit `song_dir` and `out_freeze_path` with zero default target paths."""
    song_dir, out_freeze_path, _ = parse_freeze_cli_options(argv)
    return (song_dir, out_freeze_path)


def freeze_unseen_song(
    song_root: Path,
    out_freeze_path: Path,
    *,
    export_studio_arm: str = DEFAULT_EXPORT_STUDIO_ARM,
    cfg: Config | None = None,
    quiet: bool = False,
    _align_fn: object | None = None,
    _cohere_runner: object | None = None,
) -> dict[str, object]:
    # Enforce all overwrite, ear_verified, and export_studio_arm guards BEFORE importing/invoking any GPU runner!
    validate_blind_freeze_preconditions(song_root, out_freeze_path)
    resolved_export_arm = resolve_export_studio_arm(export_studio_arm)

    from deepcuts.acoustic_stem_chooser import (
        FrozenAcousticStemChooserBundle,
        compute_acoustic_stem_chooser_code_sha256,
        run_canonical_phase96_acoustic_stem_chooser,
    )
    from deepcuts.clean_evidence_viterbi import (
        FrozenCleanEvidenceViterbiBundle,
        compute_clean_evidence_viterbi_code_sha256,
        run_canonical_phase98_clean_evidence_viterbi,
    )
    from deepcuts.connected_phrase_optimizer import (
        FrozenConnectedPhraseBundle,
        compute_connected_phrase_code_sha256,
        run_canonical_phase99_connected_phrase_optimizer,
    )
    from deepcuts.endpoint_chooser import (
        FrozenEndpointChooserBundle,
        compute_endpoint_chooser_code_sha256,
        run_canonical_phase95_endpoint_chooser,
    )
    from deepcuts.errors import DeepcutsError
    from deepcuts.joint_span_seam_viterbi import (
        FrozenJointSpanSeamBundle,
        compute_joint_span_seam_code_sha256,
        run_canonical_phase97_joint_span_seam_viterbi,
    )
    from deepcuts.learned_refiner import compute_learned_refiner_code_sha256
    from deepcuts.phase92_contract import load_phase92_bundle
    from deepcuts.phase93_contract import load_phase93_bundle
    from deepcuts.phase101_mbr_lattice import (
        FrozenPhase101MbrLatticeBundle,
        compute_phase101_mbr_lattice_code_sha256,
        run_canonical_phase101_mbr_lattice,
    )
    from deepcuts.sequence_selector import compute_sequence_selector_code_sha256

    p92_bundle, p92_bundle_sha, p92_code_sha = _load_frozen_bundle_cached(
        load_phase92_bundle,
        REPO_ROOT / "evals" / "models" / "phase92_learned_refiner_frozen.json",
        compute_learned_refiner_code_sha256,
    )
    p93_bundle, p93_bundle_sha, p93_code_sha = _load_frozen_bundle_cached(
        load_phase93_bundle,
        REPO_ROOT / "evals" / "models" / "phase93_sequence_selector_frozen.json",
        compute_sequence_selector_code_sha256,
    )
    p95_bundle, p95_bundle_sha = _load_frozen_bundle_cached(
        FrozenEndpointChooserBundle.load,
        REPO_ROOT / "evals" / "models" / "phase95_endpoint_chooser_frozen.json",
        compute_endpoint_chooser_code_sha256,
        verify_code_sha=True,
    )
    p96_bundle, p96_bundle_sha = _load_frozen_bundle_cached(
        FrozenAcousticStemChooserBundle.load,
        REPO_ROOT / "evals" / "models" / "phase96_acoustic_stem_chooser_frozen.json",
        compute_acoustic_stem_chooser_code_sha256,
        verify_code_sha=True,
    )
    p97_bundle, p97_bundle_sha = _load_frozen_bundle_cached(
        FrozenJointSpanSeamBundle.load,
        REPO_ROOT / "evals" / "models" / "phase97_joint_span_seam_frozen.json",
        compute_joint_span_seam_code_sha256,
        verify_code_sha=True,
        expected_parent_phase96_sha256=p96_bundle_sha,
    )
    p98_bundle, p98_bundle_sha = _load_frozen_bundle_cached(
        FrozenCleanEvidenceViterbiBundle.load,
        REPO_ROOT / "evals" / "models" / "phase98_clean_evidence_viterbi_frozen.json",
        compute_clean_evidence_viterbi_code_sha256,
        verify_code_sha=True,
    )
    p99_bundle, p99_bundle_sha = _load_frozen_bundle_cached(
        FrozenConnectedPhraseBundle.load,
        REPO_ROOT / "evals" / "models" / "phase99_connected_phrase_frozen.json",
        compute_connected_phrase_code_sha256,
        verify_code_sha=True,
        expected_parent_phase98_sha256=p98_bundle_sha,
    )
    p101_bundle, p101_bundle_sha = _load_frozen_bundle_cached(
        FrozenPhase101MbrLatticeBundle.load,
        REPO_ROOT / "evals" / "models" / "phase101_mbr_lattice_frozen.json",
        compute_phase101_mbr_lattice_code_sha256,
        verify_code_sha=True,
    )

    from deepcuts.acoustic_signals import (
        compute_song_stem_sha256s,
        extract_label_free_acoustic_profile,
        resolve_alignment_vocal_pcm_16k,
    )
    from deepcuts.candidates import generate_song_line_candidates
    from deepcuts.config import load_config
    from deepcuts.corrections import build_song_alignment_snapshot
    from deepcuts.dual_lane import apply_dual_lane_stem_alignment, count_dual_lane_overlaps
    from deepcuts.evals import _is_lead_globally_gutted
    from deepcuts.intra_phrase_fusion import (
        run_phase62_intraphrase_fusion,
        select_phase62_disagreement_windows,
    )
    from deepcuts.models import Alignment
    from deepcuts.phrase_repair import (
        apply_sustained_vowel_releases,
        assemble_windowed_nano_lines,
        build_label_free_disputed_island_windows,
        compute_cohere_cache_binding_key,
        compute_normalized_tokens_sha256,
        dict_lines_to_models,
        propose_sustained_vowel_release_candidates,
        reconcile_p1b_and_selective_p2,
        repair_connected_phrases_with_cohere,
        run_canonical_phase59_post_selector_recipe,
    )
    from deepcuts.selector import (
        FrozenSelectorBundle,
        build_multi_candidate_song_graph,
        count_line_and_word_overlaps,
    )
    from deepcuts.stages.align import run_alignment
    from deepcuts.stages.align.islands import extract_vocal_features
    from deepcuts.stages.lyrics import load_lyrics_file
    from deepcuts.stages.render import export_studio_room_json, run_render
    from deepcuts.workspace import SongDir

    align_fn = _align_fn if callable(_align_fn) else run_alignment
    if _cohere_runner is None:
        from run_phase56_phrase_repair_and_windowed_nano import CoherePhase56Worker, app

        assert app is not None, "Modal is required to run prospective GPU blind freeze"
    else:
        CoherePhase56Worker = None
        app = None

    song = SongDir(song_root)
    meta = song.load_meta()
    stems = song.load_stems()
    lyr_file = song.lyrics_file()
    assert lyr_file is not None, f"Missing lyrics file in {song_root}"
    lyr_src = song.lyrics_source() or f"file:{lyr_file.name}"
    lyrics = load_lyrics_file(lyr_file, lyr_src)

    # Ensure zero presentation roles leak into any timing objective
    for ln in lyrics.lines:
        ln.role = None
        for w in ln.words:
            w.role = None

    lyrics_bytes_sha256 = hashlib.sha256(lyr_file.read_bytes()).hexdigest()
    norm_tokens_sha256 = compute_normalized_tokens_sha256(lyrics.lines)
    stem_shas = compute_song_stem_sha256s(song.root)

    if cfg is None:
        eff_cfg = load_config()
        eff_cfg.compute = "modal"
        eff_cfg.render.video = False
    else:
        eff_cfg = cfg.model_copy(deep=True)
        eff_cfg.render.video = False
        if eff_cfg.compute == "auto":
            eff_cfg.compute = "modal"
    cfg = eff_cfg

    sel_model_p = Path(cfg.align.selector_model)
    sel_path = sel_model_p if sel_model_p.is_absolute() else (REPO_ROOT / sel_model_p)
    frozen_bundle, bundle_sha = FrozenSelectorBundle.load(sel_path, verify_code_sha=True)

    # 1) Run COLD and ANCHORED Qwen3-ForcedAligner-0.6B on Modal GPU
    cold_lyr = lyrics.model_copy(deep=True)
    for cln in cold_lyr.lines:
        cln.anchor = None
        cln.anchor_end = None
    has_mach_anc = any(ln.anchor is not None for ln in lyrics.lines)

    if not quiet:
        print(f"[1/4] Running COLD Qwen3 alignment on Modal for {song.name!r}...", flush=True)
    cold_aln = align_fn(
        meta.model_copy(deep=True),
        cold_lyr,
        stems.model_copy(deep=True),
        cfg,
    )
    if has_mach_anc:
        if not quiet:
            print(
                f"[1/4] Running ANCHORED Qwen3 alignment on Modal for {song.name!r}...",
                flush=True,
            )
        anc_aln = align_fn(
            meta.model_copy(deep=True),
            lyrics.model_copy(deep=True),
            stems.model_copy(deep=True),
            cfg,
        )
    else:
        anc_aln = cold_aln.model_copy(deep=True)

    # 2) Extract 20ms SwiftF0 + Wav2Vec2 CTC Profiles & Run Frozen Phase 5.4 Selector (LRC + Anchor-Free)
    if not quiet:
        print(
            "[2/4] Extracting 20ms SwiftF0 + CTC acoustic profiles & running Phase 5.4 frozen selector...",
            flush=True,
        )
    prof = extract_label_free_acoustic_profile(
        song.root, stem_name=cold_aln.stem, use_f0=True, use_ctc_posteriors=True
    )
    assert (
        prof is not None
        and prof.f0_source == "swift_f0"
        and prof.ctc_char_log_posteriors is not None
    )
    has_sep_stems = bool(
        stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists()
    )
    is_lead_gutted = True
    lead_prof = None
    back_prof = None
    if has_sep_stems:
        lf = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)  # type: ignore[arg-type]
        bf = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)  # type: ignore[arg-type]
        is_lead_gutted = _is_lead_globally_gutted(lf.levels_db, bf.levels_db)
        lead_prof = extract_label_free_acoustic_profile(
            song.root, stem_name="lead.wav", use_f0=True, use_ctc_posteriors=False
        )
        back_prof = extract_label_free_acoustic_profile(
            song.root, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=True
        )

    pools = generate_song_line_candidates(
        cold_aln.lines,
        anc_aln.lines,
        prof,
        backing_profile=back_prof,
        has_machine_anchors=has_mach_anc,
        **frozen_bundle.generator_config,
    )
    m_graph = build_multi_candidate_song_graph(
        song.name, pools, prof, has_machine_anchors=has_mach_anc
    )
    sel_res = frozen_bundle.selector.predict(m_graph, prof)
    assert sel_res.overlaps == 0
    base_54_lines = sel_res.selected_lines

    # Anchor-Free Phase 5.4 Selector Baseline (`cold` only, `has_machine_anchors=False`)
    af_dup = [ln.model_copy(deep=True) for ln in cold_aln.lines]
    af_pools = generate_song_line_candidates(
        cold_aln.lines,
        af_dup,
        prof,
        backing_profile=back_prof,
        has_machine_anchors=False,
        **frozen_bundle.generator_config,
    )
    af_graph = build_multi_candidate_song_graph(
        song.name, af_pools, prof, has_machine_anchors=False
    )
    af_sel_res = frozen_bundle.selector.predict(af_graph, prof)
    assert af_sel_res.overlaps == 0
    af_base_54_lines = af_sel_res.selected_lines

    # 3) Resolve Exact `run_alignment` 16kHz Mono PCM & Run Cohere Nano Full-Song + Disputed Windows on Modal L4
    samps, sr, wbytes, psha, rkind = resolve_alignment_vocal_pcm_16k(
        song.root, stem_name=cold_aln.stem
    )
    lines_toks = [[w.text for w in ln.words] for ln in base_54_lines]
    cohere_model_id = cfg.align.cohere_model_id
    full_bind_sha = compute_cohere_cache_binding_key(
        pcm_16k_sha256=psha,
        lines_or_tokens=lines_toks,
        model_id=cohere_model_id,
    )

    if not quiet:
        print(
            f"[3/4] Running Cohere Nano full-song + disputed windows (route={rkind}, pcm_sha={psha[:16]}...)...",
            flush=True,
        )
    full_req = [
        {
            "song_key": song.name,
            "dataset": "prospective_blind_freeze",
            "pcm_16k_sha256": psha,
            "wav_16k_mono_bytes": wbytes,
            "lines_tokens": lines_toks,
        }
    ]
    if _cohere_runner is not None:
        full_doc = dict(_cohere_runner.run_full_songs(full_req)[0])  # type: ignore[attr-defined]
        full_doc.pop("wav_16k_mono_bytes", None)
        full_doc["model_id"] = cohere_model_id
        full_doc["cache_binding_sha256"] = full_bind_sha
        full_nano_lines = dict_lines_to_models(
            full_doc["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
            "cohere_boundary_10ms",
        )
        asr_doc = full_doc["cohere_verbatim_asr_10ms"]  # type: ignore[assignment]
        cand_wins = build_label_free_disputed_island_windows(
            song.name,
            base_54_lines,
            full_nano_lines,
            asr_doc,
            prof,
            samps,
            sr,
            psha,
            model_id=cohere_model_id,
            max_single_chunk_s=34.5,
        )
        af_cand_wins = build_label_free_disputed_island_windows(
            f"{song.name}__anchor_free",
            af_base_54_lines,
            full_nano_lines,
            asr_doc,
            prof,
            samps,
            sr,
            psha,
            model_id=cohere_model_id,
            max_single_chunk_s=34.5,
        )
        all_win_results = []
        if cand_wins:
            for w_spec, w_out in zip(
                cand_wins,
                _cohere_runner.run_forced_windows(cand_wins),  # type: ignore[attr-defined]
                strict=True,
            ):
                enriched = dict(w_out)
                enriched.pop("wav_16k_mono_bytes", None)
                enriched["model_id"] = cohere_model_id
                enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                all_win_results.append(enriched)
        af_win_results = []
        if af_cand_wins:
            for w_spec, w_out in zip(
                af_cand_wins,
                _cohere_runner.run_forced_windows(af_cand_wins),  # type: ignore[attr-defined]
                strict=True,
            ):
                enriched = dict(w_out)
                enriched.pop("wav_16k_mono_bytes", None)
                enriched["model_id"] = cohere_model_id
                enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                af_win_results.append(enriched)
    else:
        assert app is not None and CoherePhase56Worker is not None
        with app.run():
            worker = CoherePhase56Worker()
            full_doc = dict(worker.run_full_songs.remote(full_req)[0])
            full_doc.pop("wav_16k_mono_bytes", None)
            full_doc["model_id"] = cohere_model_id
            full_doc["cache_binding_sha256"] = full_bind_sha

            full_nano_lines = dict_lines_to_models(
                full_doc["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
                "cohere_boundary_10ms",
            )
            asr_doc = full_doc["cohere_verbatim_asr_10ms"]  # type: ignore[assignment]

            cand_wins = build_label_free_disputed_island_windows(
                song.name,
                base_54_lines,
                full_nano_lines,
                asr_doc,
                prof,
                samps,
                sr,
                psha,
                model_id=cohere_model_id,
                max_single_chunk_s=34.5,
            )
            af_cand_wins = build_label_free_disputed_island_windows(
                f"{song.name}__anchor_free",
                af_base_54_lines,
                full_nano_lines,
                asr_doc,
                prof,
                samps,
                sr,
                psha,
                model_id=cohere_model_id,
                max_single_chunk_s=34.5,
            )
            all_win_results = []
            if cand_wins:
                for w_spec, w_out in zip(
                    cand_wins, worker.run_forced_windows.remote(cand_wins), strict=True
                ):
                    enriched = dict(w_out)
                    enriched.pop("wav_16k_mono_bytes", None)
                    enriched["model_id"] = cohere_model_id
                    enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                    all_win_results.append(enriched)

            af_win_results = []
            if af_cand_wins:
                for w_spec, w_out in zip(
                    af_cand_wins, worker.run_forced_windows.remote(af_cand_wins), strict=True
                ):
                    enriched = dict(w_out)
                    enriched.pop("wav_16k_mono_bytes", None)
                    enriched["model_id"] = cohere_model_id
                    enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                    af_win_results.append(enriched)

    # 4) Compute All 20 Prospective Arms (LRC-Available + Anchor-Free, Phase 5.7 + Phase 5.8 Dual-Lane)
    if not quiet:
        print("[4/4] Sealing all 20 prospective arms and verifying invariants...", flush=True)

    def _compute_regime_arms(
        base_lns: list,
        win_res: list[dict[str, object]],
        cand_win_specs: list[dict[str, object]],
    ):
        merged_nano = assemble_windowed_nano_lines(full_nano_lines, win_res)
        fp2 = repair_connected_phrases_with_cohere(
            base_lns,
            merged_nano,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
        )
        fp2_rc, _ = propose_sustained_vowel_release_candidates(
            fp2.repaired_lines,
            fp2.chosen_sources,
            prof,
            asr_doc["chunks"],  # type: ignore[arg-type]
        )
        fp2_p3 = apply_sustained_vowel_releases(fp2.repaired_lines, fp2_rc)

        bno = reconcile_p1b_and_selective_p2(
            base_lns,
            full_nano_lines,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
            precomputed_window_results=win_res,
            profile=prof,
            mode="p1b_with_selective_p2",
            disagreement_review_ms=500.0,
            use_sustained_release_repair=False,
        )
        assert bno.selective_p2_result is not None
        bp1_rel = reconcile_p1b_and_selective_p2(
            base_lns,
            full_nano_lines,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
            precomputed_window_results=win_res,
            profile=prof,
            mode="p1b_with_selective_p2",
            disagreement_review_ms=500.0,
            use_sustained_release_repair=True,
        )
        bsp2_rel = reconcile_p1b_and_selective_p2(
            base_lns,
            full_nano_lines,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
            precomputed_window_results=win_res,
            profile=prof,
            mode="selective_p2",
            disagreement_review_ms=500.0,
            use_sustained_release_repair=True,
        )
        diffs = sum(
            1
            for fln, sln in zip(
                fp2.repaired_lines, bno.selective_p2_result.repaired_lines, strict=True
            )
            for fw, sw in zip(fln.words, sln.words, strict=True)
            if (fw.start, fw.end) != (sw.start, sw.end)
        )
        dl_p1b = apply_dual_lane_stem_alignment(
            bp1_rel.primary_lines, lead_prof, back_prof, is_lead_gutted=is_lead_gutted
        )
        dl_sp2 = apply_dual_lane_stem_alignment(
            bsp2_rel.primary_lines, lead_prof, back_prof, is_lead_gutted=is_lead_gutted
        )
        assert count_dual_lane_overlaps(dl_p1b.lines) == (0, 0)
        assert count_dual_lane_overlaps(dl_sp2.lines) == (0, 0)

        # Canonical Phase 5.9 recipe shared across CLI, blind freeze, Studio export, and benchmark
        p59_prod = run_canonical_phase59_post_selector_recipe(
            base_lns,
            full_nano_lines,
            asr_doc,
            prof,
            song_dir_root=song.root,
            precomputed_window_results=win_res,
            lead_wav_override=stems.lead,
            backing_wav_override=stems.backing,
            phase59_phrase_mode="review_only",
            enrich_alt_interior_holds=bool(cfg.align.enrich_alt_interior_holds),
        )
        p59_auto = run_canonical_phase59_post_selector_recipe(
            base_lns,
            full_nano_lines,
            asr_doc,
            prof,
            song_dir_root=song.root,
            precomputed_window_results=win_res,
            lead_wav_override=stems.lead,
            backing_wav_override=stems.backing,
            phase59_phrase_mode="auto_guarded",
            enrich_alt_interior_holds=bool(cfg.align.enrich_alt_interior_holds),
        )
        assert count_dual_lane_overlaps(p59_prod.lines) == (0, 0)
        assert count_dual_lane_overlaps(p59_auto.lines) == (0, 0)

        # Phase 6.2.1 pre-registered challenger arms evaluated under the EXACT production selective window budget!
        p59_win_ids = set(p59_prod.p57_bundle.selected_window_ids) | set(
            p59_prod.phase59_selected_window_ids
        )
        p621_sel_specs = select_phase62_disagreement_windows(
            cand_win_specs, p59_prod.lines, full_nano_lines, profile=prof, asr_doc=asr_doc
        )
        p621_win_ids = p59_win_ids | {
            str(w.get("window_id", "")) for w in p621_sel_specs if w.get("window_id")
        }
        p621_budget_wins = [w for w in win_res if str(w.get("window_id", "")) in p621_win_ids]

        p621a = run_phase62_intraphrase_fusion(
            p59_prod.lines,
            full_nano_lines,
            asr_doc,
            p621_budget_wins,
            prof,
            candidate_windows=cand_win_specs,
            enable_62a_onsets=True,
            enable_62b_releases=False,
            enable_62c_review_queue=False,
        )
        p621ab = run_phase62_intraphrase_fusion(
            p59_prod.lines,
            full_nano_lines,
            asr_doc,
            p621_budget_wins,
            prof,
            candidate_windows=cand_win_specs,
            enable_62a_onsets=True,
            enable_62b_releases=True,
            enable_62c_review_queue=False,
        )
        p621c_unapplied = run_phase62_intraphrase_fusion(
            p59_prod.lines,
            full_nano_lines,
            asr_doc,
            p621_budget_wins,
            prof,
            candidate_windows=cand_win_specs,
            enable_62a_onsets=True,
            enable_62b_releases=False,
            enable_62c_review_queue=True,
        )
        assert count_dual_lane_overlaps(p621a.lines) == (0, 0)
        assert count_dual_lane_overlaps(p621ab.lines) == (0, 0)
        assert count_dual_lane_overlaps(p621c_unapplied.lines) == (0, 0)
        return (
            fp2,
            fp2_p3,
            bno,
            bp1_rel,
            bsp2_rel,
            diffs,
            dl_p1b,
            dl_sp2,
            p59_prod,
            p59_auto,
            p621a,
            p621ab,
            p621c_unapplied,
            sorted(p621_win_ids),
        )

    (
        fp2,
        fp2_p3,
        b_no_rel,
        b_p1b_rel,
        b_sel_p2_rel,
        sel_vs_full_diffs,
        dl_p1b,
        dl_sp2,
        p59_prod,
        p59_auto,
        p621a,
        p621ab,
        p621c_unapplied,
        p621_budget_win_ids,
    ) = _compute_regime_arms(base_54_lines, all_win_results, cand_wins)
    (
        af_fp2,
        _af_fp2_p3,
        af_b_no_rel,
        af_b_p1b_rel,
        af_b_sel_p2_rel,
        af_sel_vs_full_diffs,
        af_dl_p1b,
        af_dl_sp2,
        af_p59_prod,
        af_p59_auto,
        af_p621a,
        af_p621ab,
        af_p621c_unapplied,
        af_p621_budget_win_ids,
    ) = _compute_regime_arms(af_base_54_lines, af_win_results, af_cand_wins)

    # Seal pre-registered Phase 7.2 challenger arms (`7.2A`, `7.2B`, `7.2A+B`) alongside 6.2.1A control
    from deepcuts.phase72_rescue import run_phase72_post_fusion_rescue
    from deepcuts.phrase_repair import extract_ungated_vocals_profile
    from deepcuts.stages.align import find_pure_backing_choir_spans
    from deepcuts.stages.align.islands import extract_vocal_features

    p72_lf_lvl: list[float] = []
    p72_lf_fs = 0.05
    p101_lead_lvl: list[float] | None = None
    p101_back_lvl: list[float] | None = None
    p101_stem_fs = 0.05
    p72_choir_spans: list[tuple[float, float]] = []
    p72_u_prof = None
    p72_b_ctc = None
    if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
        _lf72 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
        _bf72 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
        p72_lf_lvl, p72_lf_fs = _lf72.levels_db, _lf72.frame_s
        p101_lead_lvl, p101_back_lvl, p101_stem_fs = (
            _lf72.levels_db,
            _bf72.levels_db,
            _lf72.frame_s,
        )
        if not is_lead_gutted:
            p72_choir_spans = find_pure_backing_choir_spans(
                _lf72.levels_db, _bf72.levels_db, _lf72.frame_s
            )
            if p72_choir_spans:
                p72_u_prof = extract_ungated_vocals_profile(song.root, use_f0=True)
                p72_b_ctc = extract_label_free_acoustic_profile(
                    song.root, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=True
                )

    p72a_arm = run_phase72_post_fusion_rescue(
        p621a.lines,
        full_nano_lines=full_nano_lines,
        routed_profile=prof,
        asr_doc=asr_doc,
        ungated_vocals_profile=p72_u_prof,
        backing_ctc_profile=p72_b_ctc,
        lead_levels_db=p72_lf_lvl,
        lead_frame_s=p72_lf_fs,
        choir_spans=p72_choir_spans,
        enable_72a_phrase_promotion=True,
        enable_72b_choir_raw_vocal_rescue=False,
    )
    p72b_arm = run_phase72_post_fusion_rescue(
        p621a.lines,
        full_nano_lines=full_nano_lines,
        routed_profile=prof,
        asr_doc=asr_doc,
        ungated_vocals_profile=p72_u_prof,
        backing_ctc_profile=p72_b_ctc,
        lead_levels_db=p72_lf_lvl,
        lead_frame_s=p72_lf_fs,
        choir_spans=p72_choir_spans,
        enable_72a_phrase_promotion=False,
        enable_72b_choir_raw_vocal_rescue=True,
    )
    p72ab_arm = run_phase72_post_fusion_rescue(
        p621a.lines,
        full_nano_lines=full_nano_lines,
        routed_profile=prof,
        asr_doc=asr_doc,
        ungated_vocals_profile=p72_u_prof,
        backing_ctc_profile=p72_b_ctc,
        lead_levels_db=p72_lf_lvl,
        lead_frame_s=p72_lf_fs,
        choir_spans=p72_choir_spans,
        enable_72a_phrase_promotion=True,
        enable_72b_choir_raw_vocal_rescue=True,
    )

    from deepcuts.phase82_micro_seams import run_phase82_micro_seam_refinement

    p621_sel_wins = [
        w for w in all_win_results if str(w.get("window_id", "")) in set(p621_budget_win_ids)
    ]
    p82a_arm = run_phase82_micro_seam_refinement(
        p72ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        candidate_windows=cand_wins,
        enable_82a_seams=True,
        enable_82b_releases=False,
    )
    p82b_arm = run_phase82_micro_seam_refinement(
        p72ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        candidate_windows=cand_wins,
        enable_82a_seams=False,
        enable_82b_releases=True,
    )
    p72ab_plus_p82ab_arm = run_phase82_micro_seam_refinement(
        p72ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        candidate_windows=cand_wins,
        enable_82a_seams=True,
        enable_82b_releases=True,
    )
    assert count_dual_lane_overlaps(p72ab_plus_p82ab_arm.lines) == (0, 0)

    from deepcuts.learned_refiner import run_canonical_phase92_refinement

    p92_arm = run_canonical_phase92_refinement(
        p72ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        p92_bundle,
        candidate_windows=cand_wins,
    )
    if count_dual_lane_overlaps(p92_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Phase 9.2 arm with overlapping timings.")

    from deepcuts.sequence_selector import run_canonical_phase93_sequence_selection

    p93_arm = run_canonical_phase93_sequence_selection(
        p92_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        p93_bundle,
        candidate_windows=cand_wins,
    )
    if count_dual_lane_overlaps(p93_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Phase 9.3 arm with overlapping timings.")

    p622_for_95 = run_phase62_intraphrase_fusion(
        p621a.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        candidate_windows=cand_wins,
        enable_62a_onsets=False,
        enable_622_early_seams=True,
        enable_62b_releases=False,
        enable_62c_review_queue=False,
    )
    p95_arm = run_canonical_phase95_endpoint_chooser(
        p72ab_plus_p82ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        p95_bundle,
        lines_621a=p621a.lines,
        lines_622=p622_for_95.lines,
        lines_72ab=p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
    )
    p96_arm = run_canonical_phase96_acoustic_stem_chooser(
        p72ab_plus_p82ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        p96_bundle,
        lines_621a=p621a.lines,
        lines_622=p622_for_95.lines,
        lines_72ab=p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        song_dir_root=song.root,
    )
    p97_arm = run_canonical_phase97_joint_span_seam_viterbi(
        p72ab_plus_p82ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        p96_bundle,
        p97_bundle,
        lines_621a=p621a.lines,
        lines_622=p622_for_95.lines,
        lines_72ab=p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        song_dir_root=song.root,
    )
    p98_arm = run_canonical_phase98_clean_evidence_viterbi(
        p72ab_plus_p82ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        p98_bundle,
        lines_621a=p621a.lines,
        lines_72ab=p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        song_dir_root=song.root,
    )
    p99_arm = run_canonical_phase99_connected_phrase_optimizer(
        p72ab_plus_p82ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p621_sel_wins,
        prof,
        p98_bundle,
        p99_bundle,
        lines_621a=p621a.lines,
        lines_72ab=p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        song_dir_root=song.root,
    )

    # Phase 10.1 MBR Lattice Decoder (both LRC-Available and Anchor-Free regimes; 0 extra GPU calls)
    p98_99_sel_wins = p621_sel_wins
    p101_arm = run_canonical_phase101_mbr_lattice(
        p72ab_plus_p82ab_arm.lines,
        full_nano_lines,
        asr_doc,
        p98_99_sel_wins,
        prof,
        p101_bundle,
        lines_621a=p621a.lines,
        lines_72ab=p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        lead_levels_db=p101_lead_lvl,
        backing_levels_db=p101_back_lvl,
        stem_frame_s=p101_stem_fs,
        song_dir_root=song.root,
    )
    if count_dual_lane_overlaps(p101_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Phase 10.1 arm with overlapping timings.")

    af_p72ab_arm = run_phase72_post_fusion_rescue(
        af_p621a.lines,
        full_nano_lines=full_nano_lines,
        routed_profile=prof,
        asr_doc=asr_doc,
        ungated_vocals_profile=p72_u_prof,
        backing_ctc_profile=p72_b_ctc,
        lead_levels_db=p72_lf_lvl,
        lead_frame_s=p72_lf_fs,
        choir_spans=p72_choir_spans,
        enable_72a_phrase_promotion=True,
        enable_72b_choir_raw_vocal_rescue=True,
    )
    af_p621_sel_wins = [
        w for w in af_win_results if str(w.get("window_id", "")) in set(af_p621_budget_win_ids)
    ]
    af_p72ab_plus_p82ab_arm = run_phase82_micro_seam_refinement(
        af_p72ab_arm.lines,
        full_nano_lines,
        asr_doc,
        af_p621_sel_wins,
        prof,
        candidate_windows=af_cand_wins,
        enable_82a_seams=True,
        enable_82b_releases=True,
    )
    if count_dual_lane_overlaps(af_p72ab_plus_p82ab_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Anchor-Free Phase 8.2 arm with overlapping timings.")

    af_p101_arm = run_canonical_phase101_mbr_lattice(
        af_p72ab_plus_p82ab_arm.lines,
        full_nano_lines,
        asr_doc,
        af_p621_sel_wins,
        prof,
        p101_bundle,
        lines_621a=af_p621a.lines,
        lines_72ab=af_p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=None,
        has_machine_anchors=False,
        lead_levels_db=p101_lead_lvl,
        backing_levels_db=p101_back_lvl,
        stem_frame_s=p101_stem_fs,
        song_dir_root=song.root,
    )
    if count_dual_lane_overlaps(af_p101_arm.lines) != (0, 0):
        raise DeepcutsError("Invalid Anchor-Free Phase 10.1 arm with overlapping timings.")

    opt_p103_arms, opt_p103_prov, opt_p103_tel = _load_and_run_optional_phase103_arms(
        repo_root=REPO_ROOT,
        song_root=song.root,
        p82ab_lines=p72ab_plus_p82ab_arm.lines,
        af_p82ab_lines=af_p72ab_plus_p82ab_arm.lines,
        full_nano_lines=full_nano_lines,
        asr_doc=asr_doc,
        sel_wins=p98_99_sel_wins,
        af_sel_wins=af_p621_sel_wins,
        prof=prof,
        lines_621a=p621a.lines,
        af_lines_621a=af_p621a.lines,
        lines_72ab=p72ab_arm.lines,
        af_lines_72ab=af_p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        lead_levels_db=p101_lead_lvl,
        backing_levels_db=p101_back_lvl,
        stem_frame_s=p101_stem_fs,
    )
    opt_p104_arms, opt_p104_prov, opt_p104_tel = _load_and_run_optional_phase104_arms(
        repo_root=REPO_ROOT,
        song_root=song.root,
        p82ab_lines=p72ab_plus_p82ab_arm.lines,
        af_p82ab_lines=af_p72ab_plus_p82ab_arm.lines,
        full_nano_lines=full_nano_lines,
        asr_doc=asr_doc,
        sel_wins=p98_99_sel_wins,
        af_sel_wins=af_p621_sel_wins,
        prof=prof,
        lines_621a=p621a.lines,
        af_lines_621a=af_p621a.lines,
        lines_72ab=p72ab_arm.lines,
        af_lines_72ab=af_p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        lead_levels_db=p101_lead_lvl,
        backing_levels_db=p101_back_lvl,
        stem_frame_s=p101_stem_fs,
    )
    opt_p105_arms, opt_p105_prov, opt_p105_tel = _load_and_run_optional_phase105_arms(
        repo_root=REPO_ROOT,
        song_root=song.root,
        p82ab_lines=p72ab_plus_p82ab_arm.lines,
        af_p82ab_lines=af_p72ab_plus_p82ab_arm.lines,
        full_nano_lines=full_nano_lines,
        asr_doc=asr_doc,
        sel_wins=p98_99_sel_wins,
        af_sel_wins=af_p621_sel_wins,
        prof=prof,
        lines_621a=p621a.lines,
        af_lines_621a=af_p621a.lines,
        lines_72ab=p72ab_arm.lines,
        af_lines_72ab=af_p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        lead_levels_db=p101_lead_lvl,
        backing_levels_db=p101_back_lvl,
        stem_frame_s=p101_stem_fs,
    )
    opt_p113_arms, opt_p113_prov, opt_p113_tel = _load_and_run_optional_phase113_arms(
        repo_root=REPO_ROOT,
        song_root=song.root,
        p82ab_lines=p72ab_plus_p82ab_arm.lines,
        af_p82ab_lines=af_p72ab_plus_p82ab_arm.lines,
        full_nano_lines=full_nano_lines,
        asr_doc=asr_doc,
        sel_wins=p98_99_sel_wins,
        af_sel_wins=af_p621_sel_wins,
        prof=prof,
        lines_621a=p621a.lines,
        af_lines_621a=af_p621a.lines,
        lines_72ab=p72ab_arm.lines,
        af_lines_72ab=af_p72ab_arm.lines,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines if has_mach_anc else None,
        has_machine_anchors=has_mach_anc,
        lead_levels_db=p101_lead_lvl,
        backing_levels_db=p101_back_lvl,
        stem_frame_s=p101_stem_fs,
    )
    opt_mpl_arms, opt_mpl_prov, opt_mpl_tel, opt_mpl_sidecar = (
        _load_and_run_optional_mixed_performance_lattice_arm(
            official_lines=lyrics.lines,
            vocals_prof=prof,
            lead_prof=lead_prof,
            backing_prof=back_prof,
            asr_doc=asr_doc,
            p105_lines=opt_p105_arms["p105_zero_encoder_damping"],
            p621c_lines=p621c_unapplied.lines,
            song_root=song.root,
            cfg=cfg,
            has_machine_anchors=has_mach_anc,
            lyrics_source=lyr_src,
            align_fn=_align_fn,
            cohere_runner=_cohere_runner,
            modal_app=app,
            modal_cohere_worker_cls=CoherePhase56Worker,
        )
    )

    # Also seal Phase 6.0B (`enable_60a_cohere_nano=True`) selector & end-to-end arms for prospective comparison
    p60_path = REPO_ROOT / "evals" / "models" / "phase60_two_stage_selector_frozen.json"
    p60_bundle, p60_bundle_sha = FrozenSelectorBundle.load(p60_path, verify_code_sha=True)
    p60_pools = generate_song_line_candidates(
        cold_aln.lines,
        anc_aln.lines,
        prof,
        backing_profile=back_prof,
        has_machine_anchors=has_mach_anc,
        cohere_nano_lines=full_nano_lines,
        cohere_window_results=all_win_results,
        cohere_asr_chunks=asr_doc["chunks"],  # type: ignore[arg-type]
        **p60_bundle.generator_config,
    )
    p60_graph = build_multi_candidate_song_graph(
        song.name, p60_pools, prof, has_machine_anchors=has_mach_anc
    )
    p60_sel_lines = p60_bundle.selector.predict(p60_graph, prof).selected_lines
    p60_e2e = run_canonical_phase59_post_selector_recipe(
        p60_sel_lines,
        full_nano_lines,
        asr_doc,
        prof,
        song_dir_root=song.root,
        precomputed_window_results=all_win_results,
        lead_wav_override=stems.lead,
        backing_wav_override=stems.backing,
        phase59_phrase_mode="review_only",
        enrich_alt_interior_holds=bool(cfg.align.enrich_alt_interior_holds),
    )

    af_p60_pools = generate_song_line_candidates(
        cold_aln.lines,
        af_dup,
        prof,
        backing_profile=back_prof,
        has_machine_anchors=False,
        cohere_nano_lines=full_nano_lines,
        cohere_window_results=af_win_results,
        cohere_asr_chunks=asr_doc["chunks"],  # type: ignore[arg-type]
        **p60_bundle.generator_config,
    )
    af_p60_graph = build_multi_candidate_song_graph(
        song.name, af_p60_pools, prof, has_machine_anchors=False
    )
    af_p60_sel_lines = p60_bundle.selector.predict(af_p60_graph, prof).selected_lines
    af_p60_e2e = run_canonical_phase59_post_selector_recipe(
        af_p60_sel_lines,
        full_nano_lines,
        asr_doc,
        prof,
        song_dir_root=song.root,
        precomputed_window_results=af_win_results,
        lead_wav_override=stems.lead,
        backing_wav_override=stems.backing,
        phase59_phrase_mode="review_only",
        enrich_alt_interior_holds=bool(cfg.align.enrich_alt_interior_holds),
    )

    for arm_nm, arm_lns in [
        ("cold", cold_aln.lines),
        ("anchored", anc_aln.lines),
        ("phase54_baseline", base_54_lines),
        ("p1b", b_no_rel.p1b_result.repaired_lines),
        ("full_p2", fp2.repaired_lines),
        ("selective_p2", b_no_rel.selective_p2_result.repaired_lines),  # type: ignore[union-attr]
        ("p1b_plus_p3", b_p1b_rel.primary_lines),
        ("full_p2_plus_p3", fp2_p3),
        ("selective_p2_plus_p3", b_sel_p2_rel.primary_lines),
        ("af_phase54", af_base_54_lines),
        ("af_p1b", af_b_no_rel.p1b_result.repaired_lines),
        ("af_full_p2", af_fp2.repaired_lines),
        ("af_selective_p2", af_b_no_rel.selective_p2_result.repaired_lines),  # type: ignore[union-attr]
        ("af_p1b_plus_p3", af_b_p1b_rel.primary_lines),
        ("af_selective_p2_plus_p3", af_b_sel_p2_rel.primary_lines),
    ]:
        ov = count_line_and_word_overlaps(arm_lns)
        assert ov == 0, f"1D arm {arm_nm} produced {ov} overlaps!"

    sel_id_set = set(b_no_rel.selected_window_ids)
    full_win_gpu_s = round(sum(float(w.get("elapsed_gpu_s", 0.0)) for w in all_win_results), 4)
    sel_win_gpu_s = round(
        sum(
            float(w.get("elapsed_gpu_s", 0.0))
            for w in all_win_results
            if str(w["window_id"]) in sel_id_set
        ),
        4,
    )

    from deepcuts.evals import find_uncovered_vocal_windows

    uncovered_wins = (
        find_uncovered_vocal_windows(
            stems.vocals,
            p621c_unapplied.lines,
            non_vocal_spans=anc_aln.non_vocal_spans or cold_aln.non_vocal_spans,
            lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
            backing_wav=stems.backing if (stems.backing and stems.backing.exists()) else None,
        )
        if stems.vocals.exists()
        else []
    )
    uncovered_vocal_spans = [(round(w[0], 2), round(w[1], 2)) for w in uncovered_wins]

    freeze_core = {
        "schema_version": 2,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_head_full(),
        "song": song.name,
        "artist": meta.artist,
        "title": meta.title,
        "album": meta.album,
        "duration_s": round(float(meta.duration), 4),
        "lyrics_source": lyr_src,
        "lyrics_file_sha256": lyrics_bytes_sha256,
        "normalized_tokens_sha256": norm_tokens_sha256,
        "line_count": len(lyrics.lines),
        "word_count": sum(len(ln.words) for ln in lyrics.lines),
        "uncovered_vocal_spans": [list(sp) for sp in uncovered_vocal_spans],
        "has_machine_anchors": has_mach_anc,
        "presentation_roles_supplied_to_timing": False,
        "historical_phase591_control_arm": "p59_production_review_only",
        "active_production_control_arm": "p621c_surgical_alt_proposals",
        "promoted_onset_fusion_arm": "p621a_hardened_onsets",
        "pre_registered_phase72_challenger_arm": "p72ab_combined_rescue",
        "pre_registered_phase92_challenger_arm": "p72ab_plus_p92_learned",
        "pre_registered_phase93_challenger_arm": "p72ab_plus_p93_sequence",
        "pre_registered_phase82_challenger_arm": "p72ab_plus_p82ab_combined",
        "pre_registered_experimental_release_arm": "p621ab_experimental_releases",
        "frontier_prospective_arm": FRONTIER_PROSPECTIVE_ARM,
        "exported_studio_arm": resolved_export_arm,
        "phase101_challenger_telemetry": {
            "stage94a_prepass_edits_count": p101_arm.stage94a_prepass_edits_count,
            "changed_words_count": p101_arm.changed_words_count,
            "changed_starts_count": p101_arm.changed_starts_count,
            "changed_ends_count": p101_arm.changed_ends_count,
            "anchor_free_stage94a_prepass_edits_count": af_p101_arm.stage94a_prepass_edits_count,
            "anchor_free_changed_words_count": af_p101_arm.changed_words_count,
            "anchor_free_changed_starts_count": af_p101_arm.changed_starts_count,
            "anchor_free_changed_ends_count": af_p101_arm.changed_ends_count,
            **opt_p103_tel,
            **opt_p104_tel,
            **opt_p105_tel,
            **opt_p113_tel,
            **opt_mpl_tel,
        },
        "phase72_challenger_telemetry": {
            "promoted_phrase_alts_count": len(p72ab_arm.promoted_phrase_alts),
            "choir_suppressed_rescues_count": len(p72ab_arm.choir_suppressed_rescues),
        },
        "phase82_challenger_telemetry": {
            "seam_and_entrance_edits_count": len(p72ab_plus_p82ab_arm.seam_and_entrance_edits),
            "trimmed_preceding_releases_count": len(
                p72ab_plus_p82ab_arm.trimmed_preceding_releases
            ),
            "melisma_release_extensions_count": len(
                p72ab_plus_p82ab_arm.melisma_release_extensions
            ),
        },
        "phase621_challenger_telemetry": {
            "budget_window_ids": p621_budget_win_ids,
            "p621_selected_window_ids": p621a.selected_window_ids,
            "onset_edits_count": len(p621a.onset_edits),
            "trimmed_preceding_releases_count": len(p621a.trimmed_preceding_releases),
            "experimental_release_extensions_count": len(p621ab.release_extensions),
            "surgical_intraphrase_alt_indices": p621c_unapplied.queued_intraphrase_alt_indices,
            "anchor_free_budget_window_ids": af_p621_budget_win_ids,
            "anchor_free_onset_edits_count": len(af_p621a.onset_edits),
            "anchor_free_experimental_release_extensions_count": len(af_p621ab.release_extensions),
            "anchor_free_surgical_intraphrase_alt_indices": af_p621c_unapplied.queued_intraphrase_alt_indices,
        },
        "pcm_routing": {
            "route_kind": rkind,
            "pcm_16k_sha256": psha,
            "is_lead_gutted": is_lead_gutted,
            "stem_sha256s": stem_shas,
        },
        "selector_provenance": {
            "bundle_path": cfg.align.selector_model,
            "bundle_sha256": bundle_sha,
            "selector_pipeline_code_sha256": frozen_bundle.selector_pipeline_code_sha256,
            "total_candidates": m_graph.total_candidates,
            "chosen_sources": list(sel_res.chosen_sources),
            "phase60_bundle_sha256": p60_bundle_sha,
            "phase60_total_candidates": p60_graph.total_candidates,
            "phase92_refiner_bundle_sha256": p92_bundle_sha,
            "learned_refiner_code_sha256": p92_code_sha,
            "phase93_selector_bundle_sha256": p93_bundle_sha,
            "sequence_selector_code_sha256": p93_code_sha,
            "phase95_chooser_bundle_sha256": p95_bundle_sha,
            "phase96_chooser_bundle_sha256": p96_bundle_sha,
            "acoustic_stem_chooser_code_sha256": p96_bundle.acoustic_stem_chooser_code_sha256,
            "phase97_viterbi_bundle_sha256": p97_bundle_sha,
            "joint_span_seam_code_sha256": p97_bundle.joint_span_seam_code_sha256,
            "phase98_viterbi_bundle_sha256": p98_bundle_sha,
            "clean_evidence_viterbi_code_sha256": p98_bundle.clean_evidence_viterbi_code_sha256,
            "phase99_phrase_bundle_sha256": p99_bundle_sha,
            "connected_phrase_code_sha256": p99_bundle.connected_phrase_code_sha256,
            "phase101_mbr_lattice_bundle_sha256": p101_bundle_sha,
            "phase101_code_sha256": p101_bundle.phase101_code_sha256,
            **opt_p103_prov,
            **opt_p104_prov,
            **opt_p105_prov,
            **opt_p113_prov,
            **opt_mpl_prov,
        },
        "cohere_compute_and_windowing": {
            "cohere_model_id": cohere_model_id,
            "full_song_gpu_elapsed_s": full_doc["elapsed_gpu_s"],
            "full_song_audio_chunks": full_doc["num_audio_chunks"],
            "full_p2_window_count": len(all_win_results),
            "full_p2_rerun_audio_s": b_no_rel.total_candidate_window_audio_s,
            "full_p2_gpu_elapsed_s": full_win_gpu_s,
            "selective_p2_window_count": len(b_no_rel.selected_window_ids),
            "selective_p2_window_ids": b_no_rel.selected_window_ids,
            "selective_p2_rerun_audio_s": b_no_rel.selected_window_audio_s,
            "selective_p2_gpu_elapsed_s": sel_win_gpu_s,
            "selective_vs_full_p2_timestamp_diffs": sel_vs_full_diffs,
            "p1b_supported_switched_indices": b_no_rel.p1b_result.supported_switched_indices,
            "p1b_bridge_switched_indices": b_no_rel.p1b_result.bridge_switched_indices,
            "p1b_abstained_for_asr_failure": b_no_rel.p1b_result.abstained_for_asr_failure,
            "disagreement_gt_500ms_line_indices": b_no_rel.disagreement_flagged_indices,
            "p3_release_extensions_on_p1b": len(b_p1b_rel.release_candidates),
            "p3_release_extensions_on_selective_p2": len(b_sel_p2_rel.release_candidates),
            "questionable_release_line_indices": b_p1b_rel.questionable_release_indices,
            "p58_dual_lane_abstained_reason": dl_p1b.abstained_reason,
            "p58_dual_lane_realigned_backing_lines": dl_p1b.realigned_backing_lines,
            "p58_dual_lane_extended_lead_hold_lines": dl_p1b.extended_lead_hold_lines,
        },
        "anchor_free_compute_and_windowing": {
            "full_p2_window_count": len(af_win_results),
            "full_p2_rerun_audio_s": af_b_no_rel.total_candidate_window_audio_s,
            "selective_p2_window_count": len(af_b_no_rel.selected_window_ids),
            "selective_p2_rerun_audio_s": af_b_no_rel.selected_window_audio_s,
            "selective_vs_full_p2_timestamp_diffs": af_sel_vs_full_diffs,
            "p1b_supported_switched_indices": af_b_no_rel.p1b_result.supported_switched_indices,
            "p1b_bridge_switched_indices": af_b_no_rel.p1b_result.bridge_switched_indices,
            "disagreement_gt_500ms_line_indices": af_b_no_rel.disagreement_flagged_indices,
            "p3_release_extensions_on_p1b": len(af_b_p1b_rel.release_candidates),
            "p58_dual_lane_realigned_backing_lines": af_dl_p1b.realigned_backing_lines,
            "p58_dual_lane_extended_lead_hold_lines": af_dl_p1b.extended_lead_hold_lines,
        },
        "cohere_raw_outputs": {
            "full_song": full_doc,
            "all_candidate_windows": all_win_results,
            "anchor_free_candidate_windows": af_win_results,
        },
        "frozen_arms": {
            "cold": _lines_dump(cold_aln.lines),
            "anchored": _lines_dump(anc_aln.lines),
            "phase54_baseline": _lines_dump(base_54_lines),
            "cohere_nano_10ms_raw": _lines_dump(full_nano_lines),
            "p1b_audio_parity": _lines_dump(b_no_rel.p1b_result.repaired_lines),
            "full_p2": _lines_dump(fp2.repaired_lines),
            "selective_p2": _lines_dump(b_no_rel.selective_p2_result.repaired_lines),  # type: ignore[union-attr]
            "p1b_plus_p3": _lines_dump(b_p1b_rel.primary_lines),
            "full_p2_plus_p3": _lines_dump(fp2_p3),
            "selective_p2_plus_p3": _lines_dump(b_sel_p2_rel.primary_lines),
            "p1b_plus_p3_plus_p58_dual_lane": _lines_dump(dl_p1b.lines),
            "selective_p2_plus_p3_plus_p58_dual_lane": _lines_dump(dl_sp2.lines),
            "p59_production_review_only": _lines_dump(p59_prod.lines),
            "p59_auto_guarded": _lines_dump(p59_auto.lines),
            "p621a_hardened_onsets": _lines_dump(p621a.lines),
            "p621ab_experimental_releases": _lines_dump(p621ab.lines),
            "p621c_surgical_alt_proposals": _lines_dump(p621c_unapplied.lines),
            "p72a_guarded_phrase_alts": _lines_dump(p72a_arm.lines),
            "p72b_choir_raw_vocal_rescue": _lines_dump(p72b_arm.lines),
            "p72ab_combined_rescue": _lines_dump(p72ab_arm.lines),
            "p72ab_plus_p82a_seams": _lines_dump(p82a_arm.lines),
            "p72ab_plus_p82b_releases": _lines_dump(p82b_arm.lines),
            "p72ab_plus_p82ab_combined": _lines_dump(p72ab_plus_p82ab_arm.lines),
            "p72ab_plus_p92_learned": _lines_dump(p92_arm.lines),
            "p72ab_plus_p93_sequence": _lines_dump(p93_arm.lines),
            "p95_endpoint_chooser": _lines_dump(p95_arm.lines),
            "p96_acoustic_stem_chooser": _lines_dump(p96_arm.lines),
            "p97_joint_span_seam_viterbi": _lines_dump(p97_arm.lines),
            "p98_clean_evidence_viterbi": _lines_dump(p98_arm.lines),
            "p99_connected_phrase_optimizer": _lines_dump(p99_arm.lines),
            "p101_mbr_lattice": _lines_dump(p101_arm.lines),
            "phase60_selector_only": _lines_dump(p60_sel_lines),
            "phase60_plus_p59_production": _lines_dump(p60_e2e.lines),
            "anchor_free_phase54_baseline": _lines_dump(af_base_54_lines),
            "anchor_free_p1b": _lines_dump(af_b_no_rel.p1b_result.repaired_lines),
            "anchor_free_full_p2": _lines_dump(af_fp2.repaired_lines),
            "anchor_free_selective_p2": _lines_dump(
                af_b_no_rel.selective_p2_result.repaired_lines  # type: ignore[union-attr]
            ),
            "anchor_free_p1b_plus_p3": _lines_dump(af_b_p1b_rel.primary_lines),
            "anchor_free_selective_p2_plus_p3": _lines_dump(af_b_sel_p2_rel.primary_lines),
            "anchor_free_p1b_plus_p3_plus_p58_dual_lane": _lines_dump(af_dl_p1b.lines),
            "anchor_free_selective_p2_plus_p3_plus_p58_dual_lane": _lines_dump(af_dl_sp2.lines),
            "anchor_free_p59_production_review_only": _lines_dump(af_p59_prod.lines),
            "anchor_free_p59_auto_guarded": _lines_dump(af_p59_auto.lines),
            "anchor_free_p621a_hardened_onsets": _lines_dump(af_p621a.lines),
            "anchor_free_p621ab_experimental_releases": _lines_dump(af_p621ab.lines),
            "anchor_free_p621c_surgical_alt_proposals": _lines_dump(af_p621c_unapplied.lines),
            "anchor_free_p72ab_combined_rescue": _lines_dump(af_p72ab_arm.lines),
            "anchor_free_p72ab_plus_p82ab_combined": _lines_dump(af_p72ab_plus_p82ab_arm.lines),
            "anchor_free_p101_mbr_lattice": _lines_dump(af_p101_arm.lines),
            "anchor_free_phase60_selector_only": _lines_dump(af_p60_sel_lines),
            "anchor_free_phase60_plus_p59_production": _lines_dump(af_p60_e2e.lines),
            **opt_p103_arms,
            **opt_p104_arms,
            **opt_p105_arms,
            **opt_p113_arms,
            **opt_mpl_arms,
        },
    }
    required = (
        "p621a_hardened_onsets",
        "p72ab_combined_rescue",
        "p72ab_plus_p82ab_combined",
        "p72ab_plus_p92_learned",
        "p72ab_plus_p93_sequence",
        "p95_endpoint_chooser",
        "p96_acoustic_stem_chooser",
        "p97_joint_span_seam_viterbi",
        "p98_clean_evidence_viterbi",
        "p99_connected_phrase_optimizer",
        "p101_mbr_lattice",
        "anchor_free_p101_mbr_lattice",
        FRONTIER_PROSPECTIVE_ARM,
        resolved_export_arm,
    )
    for name in required:
        arm = freeze_core["frozen_arms"].get(name)
        if name in OPTIONAL_MIXED_PERFORMANCE_LATTICE_ARM_NAMES:
            if arm is None:
                raise DeepcutsError(f"Missing required freeze arm: {name}")
        elif not arm or len(arm) != len(lyrics.lines):
            raise DeepcutsError(f"Missing or incomplete required freeze arm: {name}")
    canonical_bytes = json.dumps(
        freeze_core, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    freeze_sha = hashlib.sha256(canonical_bytes).hexdigest()
    freeze_doc = {"freeze_payload_sha256": freeze_sha, **freeze_core}

    _write_text_exclusive(
        out_freeze_path,
        json.dumps(freeze_doc, indent=2, ensure_ascii=False) + "\n",
    )

    backup_aln = song.root / "alignment.pre_phase25_backup.json"
    if song.alignment_path.exists() and not backup_aln.exists():
        shutil.copy2(song.alignment_path, backup_aln)

    s1_idxs, _, _, _, _ = frozen_bundle.selector.evaluate_gate_masks_and_potentials(m_graph, prof)
    s1_srcs = [("anchored" if ci == 1 else "cold") if has_mach_anc else "cold" for ci in s1_idxs]
    snap = build_song_alignment_snapshot(
        song=song.name,
        artist=meta.artist,
        cold_lines=cold_aln.lines,
        anchored_lines=anc_aln.lines,
        selected_lines=base_54_lines,
        chosen_sources=list(sel_res.chosen_sources),
        candidate_pools=pools,
        has_machine_anchors=has_mach_anc,
        selector_bundle_sha256=bundle_sha,
        selector_pipeline_code_sha256=frozen_bundle.selector_pipeline_code_sha256,
        stage1_parent_sources=s1_srcs,
        stem_sha256s=stem_shas,
        baseline_note="Prospective blind freeze pre-review selector snapshot",
    )
    _write_text_exclusive(
        song.root / "alignment.oneshot_snapshot.json",
        snap.model_dump_json(indent=2) + "\n",
    )
    _write_text_exclusive(
        song.root / "cohere_nano_cache.json",
        json.dumps(
            {
                "schema_version": 1,
                "model_id": cohere_model_id,
                "pcm_16k_sha256": psha,
                "full_song": full_doc,
                "windows": all_win_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )

    dl_suffix = (
        "+dual_lane_v1"
        if (
            p59_prod.dual_lane_realigned_backing_lines
            or p59_prod.dual_lane_extended_lead_hold_lines
        )
        else ""
    )
    base_draft_aligner_id = (
        f"{cold_aln.aligner}+two_stage_selector+cohere_phrase_repair_selective_p2"
        f"{dl_suffix}+phase59_review_v1+phase621_ac"
    )
    if resolved_export_arm == DEFAULT_EXPORT_STUDIO_ARM:
        exported_studio_lines = p621c_unapplied.lines
        exported_uncovered_vocal_spans = uncovered_vocal_spans
        draft_aligner_id = base_draft_aligner_id
    else:
        exported_studio_lines = _prepare_exported_studio_lines(
            freeze_core["frozen_arms"][resolved_export_arm],
            p621c_unapplied.lines,
        )
        exported_uncovered_wins = (
            find_uncovered_vocal_windows(
                stems.vocals,
                exported_studio_lines,
                non_vocal_spans=anc_aln.non_vocal_spans or cold_aln.non_vocal_spans,
                lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
                backing_wav=stems.backing if (stems.backing and stems.backing.exists()) else None,
            )
            if stems.vocals.exists()
            else []
        )
        exported_uncovered_vocal_spans = [
            (round(w[0], 2), round(w[1], 2)) for w in exported_uncovered_wins
        ]
        draft_aligner_id = f"{base_draft_aligner_id}+exported_{resolved_export_arm}"

    studio_draft_aln = Alignment(
        lines=exported_studio_lines,
        aligner=draft_aligner_id,
        stem=cold_aln.stem,
        strategy="two_stage_k_selector",
        lrc_offset=anc_aln.lrc_offset,
        non_vocal_spans=anc_aln.non_vocal_spans or cold_aln.non_vocal_spans,
        uncovered_vocal_spans=exported_uncovered_vocal_spans,
        compute_backend=str(cfg.compute),
    )
    # Persist the exact review draft seen by the human reviewer separately from the selector snapshot,
    # preserving all attempted repairs and queued Studio `NANO PHRASE ALT` + `INTRA-PHRASE ALT` alternatives.
    review_draft_doc = {
        "schema_version": 1,
        "frozen_at_utc": freeze_core["frozen_at_utc"],
        "freeze_payload_sha256": freeze_sha,
        "song": song.name,
        "artist": meta.artist,
        "exported_arm": resolved_export_arm,
        "aligner": draft_aligner_id,
        "opening_repaired_line_indices": p59_prod.opening_repaired_indices,
        "blocked_melisma_line_indices": p59_prod.blocked_melisma_indices,
        "queued_phrase_alt_line_indices": p59_prod.queued_phrase_alt_indices,
        "phase621a_onset_edits_count": len(p621a.onset_edits),
        "phase621c_surgical_intraphrase_alt_indices": p621c_unapplied.queued_intraphrase_alt_indices,
        "solo_rescues": [
            {
                "line_idx": r.line_idx,
                "word_text": r.word_text,
                "original_start_s": r.original_start_s,
                "original_end_s": r.original_end_s,
                "rescued_start_s": r.rescued_start_s,
                "rescued_end_s": r.rescued_end_s,
                "reversible_no_lead_mix_span_s": list(r.reversible_no_lead_mix_span_s),
            }
            for r in p59_prod.solo_rescues
        ],
        "all_line_release_extensions_count": len(p59_prod.all_line_release_candidates),
        "uncovered_vocal_spans": [list(sp) for sp in exported_uncovered_vocal_spans],
        "lines": _lines_dump(exported_studio_lines),
    }
    _write_text_exclusive(
        song.root / "alignment.review_draft_snapshot.json",
        json.dumps(review_draft_doc, indent=2, ensure_ascii=False) + "\n",
    )

    if (
        resolved_export_arm in OPTIONAL_MIXED_PERFORMANCE_LATTICE_ARM_NAMES
        or bool(cfg.align.use_mixed_performance_lattice)
    ) and not (song.root / "official_provenance.json").exists():
        _write_text_exclusive(
            song.root / "official_provenance.json",
            json.dumps(
                {
                    "song": song.name,
                    "lyrics_source": lyr_src,
                    "freeze_payload_sha256": freeze_sha,
                    **opt_mpl_sidecar,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
        )

    song.save_alignment(studio_draft_aln)
    run_render(song, stems, cfg)
    room_json = export_studio_room_json(song, cfg)
    (song.out_dir / "studio_room.json").write_text(
        json.dumps(room_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Non-blocking background singer-attribution sidecar (strictly decoupled from frozen arms & UI)
    try:
        from deepcuts.pipeline import Pipeline

        Pipeline(cfg).attribute_singers(song, stems, studio_draft_aln)
    except Exception:
        pass

    cw = freeze_core["cohere_compute_and_windowing"]
    if not quiet:
        print(
            json.dumps(
                {
                    "status": "BLIND_FREEZE_SEALED",
                    "song": song.name,
                    "arms_sealed": len(freeze_core["frozen_arms"]),
                    "frontier_prospective_arm": FRONTIER_PROSPECTIVE_ARM,
                    "exported_studio_arm": resolved_export_arm,
                    "freeze_payload_sha256": freeze_sha,
                    "pcm_16k_sha256": psha,
                    "route_kind": rkind,
                    "is_lead_gutted": is_lead_gutted,
                    "lines": freeze_core["line_count"],
                    "words": freeze_core["word_count"],
                    "full_p2_windows": cw["full_p2_window_count"],
                    "full_p2_rerun_audio_s": cw["full_p2_rerun_audio_s"],
                    "selective_p2_windows": cw["selective_p2_window_count"],
                    "selective_p2_rerun_audio_s": cw["selective_p2_rerun_audio_s"],
                    "selective_vs_full_p2_timestamp_diffs": cw[
                        "selective_vs_full_p2_timestamp_diffs"
                    ],
                    "p1b_supported_switches": len(cw["p1b_supported_switched_indices"]),
                    "p1b_bridge_switches": len(cw["p1b_bridge_switched_indices"]),
                    "disagreement_gt_500ms_lines": len(cw["disagreement_gt_500ms_line_indices"]),
                    "p59_opening_repairs": len(p59_prod.opening_repaired_indices),
                    "p59_queued_phrase_alts": len(p59_prod.queued_phrase_alt_indices),
                    "p59_solo_rescues": len(p59_prod.solo_rescues),
                    "p3_release_extensions_p1b": cw["p3_release_extensions_on_p1b"],
                    "p58_dual_lane_realigned_backing": len(
                        p59_prod.dual_lane_realigned_backing_lines
                    ),
                    "p58_dual_lane_extended_lead_holds": len(
                        p59_prod.dual_lane_extended_lead_hold_lines
                    ),
                },
                indent=2,
            ),
            flush=True,
        )
    return freeze_doc


if __name__ == "__main__":
    target_song, target_out, target_export_arm = parse_freeze_cli_options()
    freeze_unseen_song(target_song, target_out, export_studio_arm=target_export_arm)
