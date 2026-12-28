#!/usr/bin/env python3
"""Fail-closed blind prospective freeze for Phase 12.7 singing-trained alignment challenger.

Freezes one-shot Phase 12.7 predictions (`echora-kara-700m-muq` + clean-stem `echora-kara-300m`
+ full-mix `w2v-bert` with `-24 dB` `f0_voiced` reverb gating + disagreeing-boundary `(S, E)`
2-of-3 pocket arbitration + closed-dead-zone consensus + frozen Pillar B + singing held-note
release extension) on unseen tracks WITHOUT modifying the song directory or printing any lyrics
or timestamps to stdout.

Guardrails (`AGENTS.md` §4):
- Read-only on `song_dir` (never writes `alignment.json`, `overrides.json`, or `out/`).
- Fails closed on already `ear_verified=True` tracks (reading strictly the boolean flag).
- Reads raw lyrics strictly from `lyrics.lrc` / `lyrics.txt` (never reads existing alignment spans).
- Fails closed if `swift_f0` or (when Pillar B is enabled) Wav2Vec2 CTC posteriors degrade.
- Atomic fail-closed `O_EXCL` file creation: refuses to overwrite any existing sealed freeze.
- Full-document `payload_sha256` covers EVERY key (provenance, git state, code SHAs, input hashes,
  stats, and alignment) so any post-hoc tampering is cryptographically detectable.
- Prints ONLY blind metadata + counts + SHA-256 prefixes to stdout (zero lyrics or timestamps).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from deepcuts.acoustic_signals import extract_label_free_acoustic_profile  # noqa: E402
from deepcuts.errors import DeepcutsError  # noqa: E402
from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps  # noqa: E402
from deepcuts.models import Alignment  # noqa: E402
from deepcuts.phase12_singing_aligner import (  # noqa: E402
    Phase12SingingAlignerConfig,
    Phase12SpanRunner,
    compute_phase12_singing_aligner_code_sha256,
    resolve_phase12_runtime_paths,
    run_phase12_singing_aligner,
)
from deepcuts.phase111_release_physics import (  # noqa: E402
    compute_phase111_release_physics_code_sha256,
)
from deepcuts.phase122_singing_consensus import (  # noqa: E402
    Phase122ConsensusConfig,
    W2vBertPosteriorRunner,
)
from deepcuts.phrase_repair import compute_normalized_tokens_sha256  # noqa: E402
from deepcuts.stages.align.islands import extract_vocal_features  # noqa: E402
from deepcuts.stages.lyrics import load_lyrics_file  # noqa: E402
from deepcuts.workspace import SongDir  # noqa: E402

SCHEMA_VERSION = "phase127_blind_freeze_v1"
DEFAULT_ARM_ID = "phase127_hybrid_bdis_pocket_arb"
DEFAULT_OUT_DIR = REPO_ROOT / "evals" / "runs" / "phase127_blind_freeze"


def _slugify(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", folded.strip().lower()).strip("_")
    return slug or "track"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _git_status(repo_root: Path) -> tuple[str, bool]:
    try:
        head = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        # Also ensure this freeze script itself is tracked in git when running inside repo_root.
        script_path = Path(__file__).resolve()
        if script_path.is_relative_to(repo_root.resolve()):
            rel_script = script_path.relative_to(repo_root.resolve()).as_posix()
            rc = subprocess.run(
                ["git", "ls-files", "--error-unmatch", rel_script],
                cwd=str(repo_root),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            if rc != 0:
                dirty = True
        return head, dirty
    except Exception:
        return "unknown", True


def _file_sha_in_dir(model_dir: str, filename: str) -> str | None:
    if not model_dir:
        return None
    p = Path(os.path.expanduser(model_dir)) / filename
    return _sha256_file(p) if p.is_file() else None


def _check_not_ear_verified(song_dir: Path) -> None:
    """Fail closed if `song_dir` is already marked `ear_verified=True` (reads boolean ONLY)."""
    for rel in ("alignment.json", "out/studio_room.json"):
        p = song_dir / rel
        if not p.is_file():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, dict) and bool(raw.get("ear_verified") is True):
            raise DeepcutsError(
                f"Refusing blind freeze on already ear_verified=True song ({rel}): {song_dir}"
            )


def _write_json_excl(out_path: Path, doc: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise DeepcutsError(
            f"Refusing to overwrite existing sealed blind freeze: {out_path}"
        ) from exc
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        with contextlib.suppress(OSError):
            out_path.unlink(missing_ok=True)
        raise


def verify_phase12_freeze_payload_sha256(doc: dict[str, Any]) -> bool:
    """Recompute and verify full-document `payload_sha256` of a sealed Phase 12 freeze JSON."""
    expected = doc.get("payload_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    doc_core = {k: v for k, v in doc.items() if k != "payload_sha256"}
    return _sha256_json(doc_core) == expected


def _resolve_stem(stems: Any | None, attr: str, src: Path, filename: str) -> Path | None:
    cand = getattr(stems, attr, None) if stems is not None else None
    if cand is not None and Path(cand).is_file():
        return Path(cand)
    fb = src / "stems" / filename
    return fb if fb.is_file() else None


def freeze_phase12_track(
    song_dir: Path,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    slug: str | None = None,
    arm_id: str = DEFAULT_ARM_ID,
    config: Phase12SingingAlignerConfig | None = None,
    consensus_config: Phase122ConsensusConfig | None = None,
    require_three_model: bool = True,
    require_clean_stem_secondary: bool = True,
    require_clean_git: bool = False,
    profile_override: Any | None = None,
    span_runner: Phase12SpanRunner | None = None,
    secondary_span_runner: Phase12SpanRunner | None = None,
    w2vbert_runner: W2vBertPosteriorRunner | None = None,
    repo_root: Path = REPO_ROOT,
) -> tuple[Path, dict[str, Any]]:
    """Run one-shot blind Phase 12.7 alignment on `song_dir` and seal to `out_dir` via `O_EXCL`."""
    src = Path(song_dir).expanduser().resolve()
    if not (src / "meta.json").is_file():
        raise DeepcutsError(f"Missing meta.json in song directory: {src}")

    _check_not_ear_verified(src)

    git_head, git_dirty = _git_status(repo_root)
    if require_clean_git and git_dirty:
        raise DeepcutsError(
            "Refusing to create blind freeze on dirty or untracked git tree (--require-clean-git)."
        )

    sd = SongDir(src)
    meta = sd.load_meta()
    eff_slug = _slugify(slug or f"{meta.artist}_{meta.title}")
    out_path = Path(out_dir).expanduser().resolve() / f"{eff_slug}_phase127_blind_freeze.json"
    if out_path.exists():
        raise DeepcutsError(f"Refusing to overwrite existing sealed blind freeze: {out_path}")

    stems = sd.load_stems() if sd.stems_path.exists() else None
    mix_audio = sd.audio if sd.audio.exists() else None
    if mix_audio is None or not mix_audio.is_file():
        raise DeepcutsError(f"Missing full-mix audio.wav in song directory: {src}")

    vocals_wav = _resolve_stem(stems, "vocals", src, "vocals.wav")
    instrumental_wav = _resolve_stem(stems, "instrumental", src, "instrumental.wav")
    lead_wav = _resolve_stem(stems, "lead", src, "lead.wav")
    back_wav = _resolve_stem(stems, "backing", src, "backing.wav")

    if require_clean_stem_secondary and vocals_wav is None:
        raise DeepcutsError(
            f"Phase 12.7 freeze requires stems/vocals.wav for clean-stem 300m secondary: {src}"
        )

    lyr_file = sd.lyrics_file()
    if lyr_file is None or not lyr_file.is_file():
        raise DeepcutsError(f"Missing raw lyrics.lrc / lyrics.txt in song directory: {src}")
    lyrics_obj = load_lyrics_file(lyr_file, sd.lyrics_source() or "file")
    if not lyrics_obj.lines:
        raise DeepcutsError(f"Raw lyrics file contains zero lines: {lyr_file}")
    # Strip any pre-existing timing fields so inference is strictly untimed input
    untimed_lines = [
        ln.model_copy(
            update={
                "words": [
                    w.model_copy(update={"start": None, "end": None, "curve": None})
                    for w in ln.words
                ]
            },
            deep=True,
        )
        for ln in lyrics_obj.lines
    ]

    base_cfg = (
        config
        if config is not None
        else Phase12SingingAlignerConfig(
            language=meta.language,
            consensus_mode="three_model" if require_three_model else "auto",
            enable_pillar_b=True,
            enable_lane_background_head=True,
            enable_vocable_guard=True,
            enable_clean_stem_tail_trim=True,
            enable_crush_seam_rescue=True,
            enable_clean_stem_secondary=True,
            enable_singing_held_note_extender=True,
        )
    )
    eff_cfg = resolve_phase12_runtime_paths(base_cfg) if span_runner is None else base_cfg
    c_cfg = consensus_config if consensus_config is not None else Phase122ConsensusConfig()

    # Fail closed BEFORE running slow inference if required capabilities are disabled.
    if require_three_model and eff_cfg.consensus_mode != "three_model":
        raise DeepcutsError(
            f"Blind freeze requires consensus_mode='three_model', got {eff_cfg.consensus_mode!r}"
        )
    if require_clean_stem_secondary and not eff_cfg.enable_clean_stem_secondary:
        raise DeepcutsError("Blind freeze requires enable_clean_stem_secondary=True.")

    t0 = time.perf_counter()
    prof = profile_override
    lead_db = None
    backing_db = None
    stem_fs = 0.05
    if prof is None and vocals_wav is not None:
        prof = extract_label_free_acoustic_profile(
            src,
            stem_name="vocals.wav",
            use_f0=True,
            use_ctc_posteriors=eff_cfg.enable_pillar_b,
        )
        # P0.2 fail-closed check: never silently seal a degraded autocorr or missing-CTC profile!
        if prof is None or int(getattr(prof, "num_frames", 0) or 0) <= 0:
            raise DeepcutsError(f"Failed to extract acoustic profile for blind freeze: {src}")
        if getattr(prof, "f0_source", None) != "swift_f0":
            raise DeepcutsError(
                f"Blind freeze requires f0_source='swift_f0', got {getattr(prof, 'f0_source', None)!r}"
            )
        if eff_cfg.enable_pillar_b and getattr(prof, "ctc_char_log_posteriors", None) is None:
            raise DeepcutsError(
                "Blind freeze with enable_pillar_b=True requires non-None Wav2Vec2 CTC posteriors."
            )

    if lead_wav is not None and back_wav is not None:
        lf = extract_vocal_features(lead_wav, use_vad=False, use_f0=False)
        bf = extract_vocal_features(back_wav, use_vad=False, use_f0=False)
        lead_db, backing_db, stem_fs = lf.levels_db, bf.levels_db, lf.frame_s

    try:
        res = run_phase12_singing_aligner(
            mix_audio,
            untimed_lines,
            duration_s=float(meta.duration),
            config=eff_cfg,
            profile=prof,
            secondary_audio_path=vocals_wav,
            lead_levels_db=lead_db,
            backing_levels_db=backing_db,
            stem_frame_s=stem_fs,
            span_runner=span_runner,
            secondary_span_runner=secondary_span_runner,
            w2vbert_runner=w2vbert_runner,
            consensus_config=c_cfg,
        )
    except DeepcutsError as exc:
        # Redact any raw worker stdout payload on error so blind timestamps can never leak!
        msg = str(exc)
        if "invalid JSON" in msg or "spans" in msg:
            raise DeepcutsError(
                f"Phase 12 worker failed during blind freeze for {eff_slug} (output redacted)."
            ) from None
        raise
    elapsed_s = round(time.perf_counter() - t0, 2)

    if require_three_model and res.consensus_mode_used != "three_model":
        raise DeepcutsError(
            f"Blind freeze expected consensus_mode_used='three_model', got {res.consensus_mode_used!r}"
        )
    if require_clean_stem_secondary and res.consensus_stats.get("secondary_clean_stem") != 1:
        raise DeepcutsError(
            "Blind freeze expected secondary_clean_stem=1 (clean-stem 300m active)."
        )

    overlaps = _count_explicit_lane_finite_overlaps(res.lines)
    if overlaps != (0, 0):
        raise DeepcutsError(f"Sealed alignment has non-zero intra-lane overlaps: {overlaps}")

    aln = Alignment(
        lines=res.lines,
        aligner=res.backend_tag,
        stem=mix_audio.name,
        strategy="singing_full_mix",
        compute_backend="local",
    )
    raw_lyr_text = lyr_file.read_text(encoding="utf-8")
    nfkc_lyr_sha = hashlib.sha256(
        unicodedata.normalize("NFKC", raw_lyr_text).encode("utf-8")
    ).hexdigest()

    input_hashes: dict[str, Any] = {
        "audio_file": mix_audio.name,
        "audio_sha256": _sha256_file(mix_audio),
        "vocals_sha256": _sha256_file(vocals_wav) if vocals_wav is not None else None,
        "instrumental_sha256": (
            _sha256_file(instrumental_wav) if instrumental_wav is not None else None
        ),
        "lead_sha256": _sha256_file(lead_wav) if lead_wav is not None else None,
        "backing_sha256": _sha256_file(back_wav) if back_wav is not None else None,
        "meta_sha256": _sha256_file(src / "meta.json"),
        "lyrics_file": lyr_file.name,
        "lyrics_raw_sha256": _sha256_file(lyr_file),
        "lyrics_nfkc_sha256": nfkc_lyr_sha,
        "normalized_tokens_sha256": compute_normalized_tokens_sha256(untimed_lines),
    }
    alignment_dict = aln.model_dump(mode="json")
    src_dir = Path(repo_root).resolve() / "src" / "deepcuts"

    doc_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "arm_id": arm_id,
        "song": unicodedata.normalize("NFC", f"{meta.artist} - {meta.title}"),
        "slug": eff_slug,
        "artist": meta.artist,
        "title": meta.title,
        "language": meta.language,
        "duration_s": float(meta.duration),
        "frozen_at_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "elapsed_s": elapsed_s,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "phase12_code_sha256": compute_phase12_singing_aligner_code_sha256(src_dir),
        "pillar_b_code_sha256": compute_phase111_release_physics_code_sha256(src_dir),
        "backend_tag": res.backend_tag,
        "model_provenance": {
            "primary_model": Path(eff_cfg.model_dir).name if eff_cfg.model_dir else "",
            "primary_config_sha256": _file_sha_in_dir(eff_cfg.model_dir, "config.json"),
            "fusion_mode": res.fusion_mode,
            "fusion_model": Path(eff_cfg.fusion_model).name if eff_cfg.fusion_model else "",
            "fusion_config_sha256": _file_sha_in_dir(eff_cfg.fusion_model, "config.json"),
            "secondary_model": (
                Path(eff_cfg.secondary_model_dir).name if eff_cfg.secondary_model_dir else ""
            ),
            "secondary_config_sha256": _file_sha_in_dir(eff_cfg.secondary_model_dir, "config.json"),
            "secondary_clean_stem_used": bool(res.consensus_stats.get("secondary_clean_stem") == 1),
            "w2vbert_model": (
                Path(eff_cfg.w2vbert_model_dir).name if eff_cfg.w2vbert_model_dir else ""
            ),
            "w2vbert_config_sha256": _file_sha_in_dir(eff_cfg.w2vbert_model_dir, "config.json"),
            "w2vbert_vocab_sha256": _file_sha_in_dir(eff_cfg.w2vbert_model_dir, "vocab.json"),
            "consensus_mode_used": res.consensus_mode_used,
            "clean_stem_f0_gate_db": c_cfg.clean_stem_f0_gate_db,
            "disagree_thr_s": c_cfg.disagree_thr_s,
            "max_bridge_words": c_cfg.max_bridge_words,
            "enable_independent_end_lag": c_cfg.enable_independent_end_lag,
            "c2of3_min_73_s": c_cfg.c2of3_min_73_s,
            "c2of3_max_3w_s": c_cfg.c2of3_max_3w_s,
            "c2of3_min_7w_s": c_cfg.c2of3_min_7w_s,
            "c2of3_min_margin_s": c_cfg.c2of3_min_margin_s,
            "micro_start_agree_s": c_cfg.micro_start_agree_s,
            "micro_end_agree_s": c_cfg.micro_end_agree_s,
            "micro_end_wb_agree_s": c_cfg.micro_end_wb_agree_s,
            "w_end_wb": c_cfg.w_end_wb,
            "w_start_700_clean_sec": c_cfg.w_start_700_clean_sec,
            "w_start_300_clean_sec": c_cfg.w_start_300_clean_sec,
            "enable_pillar_b": eff_cfg.enable_pillar_b,
            "enable_vocable_guard": eff_cfg.enable_vocable_guard,
            "enable_clean_stem_tail_trim": eff_cfg.enable_clean_stem_tail_trim,
            "enable_crush_seam_rescue": eff_cfg.enable_crush_seam_rescue,
            "enable_clean_stem_secondary": eff_cfg.enable_clean_stem_secondary,
            "enable_singing_held_note_extender": eff_cfg.enable_singing_held_note_extender,
            "profile_f0_source": getattr(prof, "f0_source", None) if prof is not None else None,
            "profile_has_ctc_posteriors": bool(
                prof is not None and getattr(prof, "ctc_char_log_posteriors", None) is not None
            ),
        },
        "blind_integrity": {
            "blind_mode": True,
            "audio_listened": False,
            "timestamps_inspected": False,
            "lyrics_inspected": False,
            "read_only_song_dir": True,
            "stdout_printed_no_lyrics_or_timestamps": True,
        },
        "summary_counts": {
            "n_lines": len(res.lines),
            "n_words": sum(len(ln.words) for ln in res.lines),
            "pillar_b_edits_count": res.pillar_b_edits_count,
            "interpolated_words_count": res.interpolated_words_count,
            "explicit_lane_overlaps": list(overlaps),
        },
        "consensus_stats": dict(res.consensus_stats),
        "input_hashes": input_hashes,
        "alignment": alignment_dict,
    }
    payload_sha = _sha256_json(doc_core)
    doc = {**doc_core, "payload_sha256": payload_sha}

    _write_json_excl(out_path, doc)
    return out_path, doc


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Seal one-shot blind Phase 12.7 challenger predictions (O_EXCL, zero inspection)."
    )
    ap.add_argument(
        "song_dirs",
        nargs="+",
        type=Path,
        help="One or more ~/deepcuts/<Artist - Title> song directories",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for sealed JSON freezes (default: {DEFAULT_OUT_DIR})",
    )
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for singing workers")
    ap.add_argument(
        "--allow-dirty-git",
        action="store_true",
        help="Allow creating a freeze on a dirty git tree (default: fail closed on dirty git)",
    )
    args = ap.parse_args()

    for sd_path in args.song_dirs:
        meta_path = sd_path.expanduser().resolve() / "meta.json"
        if not meta_path.is_file():
            raise DeepcutsError(f"Missing meta.json in {sd_path}")
        lang = json.loads(meta_path.read_text(encoding="utf-8")).get("language", "eng")
        cfg = Phase12SingingAlignerConfig(
            language=str(lang or "eng"),
            num_threads=int(args.threads),
            consensus_mode="three_model",
            enable_pillar_b=True,
            enable_lane_background_head=True,
            enable_vocable_guard=True,
            enable_clean_stem_tail_trim=True,
            enable_crush_seam_rescue=True,
            enable_clean_stem_secondary=True,
            enable_singing_held_note_extender=True,
        )
        out_p, doc = freeze_phase12_track(
            sd_path,
            out_dir=args.out_dir,
            config=cfg,
            require_three_model=True,
            require_clean_stem_secondary=True,
            require_clean_git=not bool(args.allow_dirty_git),
        )
        sc = doc["summary_counts"]
        ih = doc["input_hashes"]
        mp = doc["model_provenance"]
        # Blind stdout contract: ONLY metadata, counts, and SHA-256 prefixes (ZERO lyrics/timestamps!)
        print(
            f"SEALED {doc['slug']} -> {out_p}\n"
            f"  lines={sc['n_lines']} words={sc['n_words']} "
            f"consensus={mp['consensus_mode_used']} clean_sec={int(mp['secondary_clean_stem_used'])} "
            f"f0={mp['profile_f0_source']} ctc={int(mp['profile_has_ctc_posteriors'])} "
            f"pb={sc['pillar_b_edits_count']} interp={sc['interpolated_words_count']} "
            f"elapsed={doc['elapsed_s']}s\n"
            f"  audio_sha={ih['audio_sha256'][:12]} vocals_sha={str(ih['vocals_sha256'])[:12]} "
            f"inst_sha={str(ih['instrumental_sha256'])[:12]} "
            f"tok_sha={ih['normalized_tokens_sha256'][:12]} "
            f"payload_sha={doc['payload_sha256'][:12]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
