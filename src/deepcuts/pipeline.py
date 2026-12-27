"""Orchestrates the stages with caching: unchanged stages are skipped on re-runs.

    ingest -> lyrics -> separate -> (asr fallback) -> align -> (diarize) -> render

Lyrics are looked up *before* the expensive separation so a missing-lyrics failure is instant.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console

from deepcuts.audio import require
from deepcuts.config import Config, expand
from deepcuts.errors import LyricsNotFound
from deepcuts.models import Alignment, Line, Lyrics, StemSet
from deepcuts.stages import ingest as ingest_stage
from deepcuts.stages.align import alignment_stem, resolve_device, run_alignment
from deepcuts.stages.align.postprocess import low_confidence
from deepcuts.stages.lyrics import fetch_lyrics, load_lyrics_file
from deepcuts.workspace import SongDir, fingerprint

STAGES = ("ingest", "lyrics", "separate", "align", "singers", "diarize", "render")

_CONFLICTING_TIMING_REFINER_OR_LATTICE_FLAGS: tuple[str, ...] = (
    "use_phase91_learned_refiner",
    "use_phase92_learned_refiner",
    "use_phase93_sequence_selector",
    "use_phase94_seam_selector",
    "use_phase95_endpoint_chooser",
    "use_phase96_acoustic_stem_chooser",
    "use_phase97_joint_span_seam_viterbi",
    "use_phase98_clean_evidence_viterbi",
    "use_phase99_connected_phrase_optimizer",
    "use_phase101_mbr_lattice",
    "use_phase103_dedup_max_marginal",
    "use_phase104_lineage_coherence",
    "use_phase113_symmetric_backbone",
    "use_phase12_singing_aligner",
)

_ISOLATED_LEGACY_POST_STAGE_FLAGS: frozenset[str] = frozenset(
    {
        "use_phrase_repair",
        "use_dual_lane_alignment",
        "use_phase59_recipe",
        "use_phase621a_intraphrase_onsets",
        "use_phase621b_sustained_releases",
        "use_phase621c_intraphrase_alt_queue",
        "use_phase622_early_onset_and_seam_fusion",
        "use_phase72a_guarded_phrase_alts",
        "use_phase72b_raw_vocal_choir_rescue",
        "use_phase82a_corroborated_seam_snap",
        "use_phase82b_phoneme_melisma_releases",
        "use_all_line_sustained_release_repair",
        "use_ungated_solo_rescue",
        "use_phase59_opening_repair",
    }
)


class _DefaultPostRecipeUnavailable(Exception):
    """Internal signal when default-only Phase 10.5 lacks offline Cohere Nano cache/windows."""


def _explicit_align_overrides(acfg: Any) -> set[str]:
    priv = getattr(acfg, "_explicit_overrides", None)
    if isinstance(priv, set):
        return priv
    fields_set = set(getattr(acfg, "model_fields_set", set()) or set())
    all_fields = set(getattr(type(acfg), "model_fields", {}).keys())
    if all_fields and fields_set == all_fields:
        return set()
    return fields_set


def _is_phase105_explicitly_set(acfg: Any) -> bool:
    return "use_phase105_zero_encoder_damping" in _explicit_align_overrides(acfg)


def _effective_use_phase105(acfg: Any) -> bool:
    """Resolve whether Phase 10.5 is active on `acfg`.

    `use_phase105_zero_encoder_damping` is `True` by default on `AlignConfig`. When a caller
    explicitly enables an earlier historical refiner/lattice flag (`91..104`) or an isolated
    pre-6.2.1 stage flag without explicitly requesting `use_phase105_zero_encoder_damping=True`,
    default `105` yields cleanly; when BOTH are explicitly set, `True` is preserved so the
    mutual-exclusion guard fails closed with `DeepcutsError`.
    """
    if not bool(getattr(acfg, "use_phase105_zero_encoder_damping", False)):
        return False
    if _is_phase105_explicitly_set(acfg):
        return True
    if any(bool(getattr(acfg, fn, False)) for fn in _CONFLICTING_TIMING_REFINER_OR_LATTICE_FLAGS):
        return False
    exp_overrides = _explicit_align_overrides(acfg)
    has_isolated_legacy = (
        bool(exp_overrides & _ISOLATED_LEGACY_POST_STAGE_FLAGS)
        and not bool(getattr(acfg, "use_phase621_production_recipe", False))
        and any(
            bool(getattr(acfg, fn, False))
            for fn in (exp_overrides & _ISOLATED_LEGACY_POST_STAGE_FLAGS)
        )
    )
    return not has_isolated_legacy


@dataclass
class MakeResult:
    song: SongDir
    outputs: dict[str, Path]
    alignment: Alignment
    flagged: list[tuple[int, float]] = field(default_factory=list)


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        force: Iterable[str] = (),
        console: Console | None = None,
        *,
        cohere_runner: object | None = None,
        phase12_runner: object | None = None,
        phase13_runner: object | None = None,
    ):
        self.cfg = cfg
        self.force = {f.strip().lower() for f in force}
        self.console = console or Console(stderr=True)
        self.cohere_runner = cohere_runner
        self.phase12_runner = phase12_runner
        self.phase13_runner = phase13_runner

    def forced(self, stage: str) -> bool:
        if stage in ("ear_verified", "holdout"):
            return stage in self.force
        return "all" in self.force or stage in self.force

    def _guard_holdout(self, song: SongDir) -> None:
        from deepcuts.errors import DeepcutsError
        from deepcuts.evals import is_holdout_song

        if is_holdout_song(song.name) and not self.forced("holdout"):
            raise DeepcutsError(
                f"Holdout track {song.name!r} is locked for blind generalization testing; "
                "pass `--force holdout` only during authorized holdout validation."
            )

    def _step(self, msg: str):
        return self.console.status(f"[bold]{msg}…")

    def _done(self, stage: str, detail: str = "", cached: bool = False) -> None:
        mark = "[dim]·[/] " if cached else "[green]✓[/] "
        note = " [dim](cached)[/]" if cached else ""
        self.console.print(f"{mark}{stage:<9} {detail}{note}")

    # ---- stages ------------------------------------------------------------------------
    def ingest(
        self,
        source: str,
        artist: str | None = None,
        title: str | None = None,
        album: str | None = None,
    ) -> SongDir:
        with self._step("Ingesting"):
            song = ingest_stage.ingest(
                source, self.cfg, artist, title, album, force=self.forced("ingest")
            )
        meta = song.load_meta()
        self._done("ingest", f"{meta.artist} — {meta.title} ({meta.duration:.0f}s)")
        return song

    def lyrics(self, song: SongDir, lyrics_file: Path | None = None) -> Lyrics | None:
        self._guard_holdout(song)
        if lyrics_file is not None:
            kind = "lrc" if lyrics_file.suffix.lower() == ".lrc" else "txt"
            song.write_lyrics(
                lyrics_file.read_text(encoding="utf-8"), kind, f"file:{lyrics_file.name}"
            )
        existing = song.lyrics_file()
        if existing and not self.forced("lyrics"):
            lyr = load_lyrics_file(existing, song.lyrics_source())
            self._done(
                "lyrics", f"{len(lyr.lines)} lines from {lyr.source}", cached=lyrics_file is None
            )
            return lyr
        with self._step("Finding lyrics"):
            try:
                content, kind, source = fetch_lyrics(song.load_meta(), self.cfg)
            except LyricsNotFound as exc:
                self.console.print(f"[yellow]![/] lyrics    {exc}")
                return None
        path = song.write_lyrics(content, kind, source)
        lyr = load_lyrics_file(path, source)
        self._done(
            "lyrics", f"{len(lyr.lines)} lines from {source}{' (synced)' if lyr.synced else ''}"
        )
        return lyr

    def separate(self, song: SongDir) -> StemSet:
        params = {
            "sep": self.cfg.separation.model_dump(mode="json"),
            "align_stem": self.cfg.align.stem,
        }
        if self.cfg.separation.backend == "mvsep":
            params["mvsep"] = self.cfg.mvsep.model_dump(mode="json")
        fp = fingerprint([song.audio], params)
        if (
            not self.forced("separate")
            and song.is_fresh("separate", fp)
            and song.stems_path.exists()
        ):
            stems = song.load_stems()
            self._done("separate", ", ".join(stems.models), cached=True)
            return stems
        from deepcuts.stages.separate import run_separation

        with self._step("Separating stems (this is the slow part)"):
            stems = run_separation(song, self.cfg)
        song.save_stems(stems)
        song.mark("separate", fp)
        self._done("separate", ", ".join(stems.models))
        return stems

    def asr(self, song: SongDir, stems: StemSet) -> Lyrics:
        meta = song.load_meta()
        if self.cfg.lyrics.asr_backend == "echora_kiki":
            from deepcuts.phase13_singing_transcriber import (
                EchoraKikiConfig,
                format_echora_kiki_lrc,
                run_echora_kiki_transcription,
            )

            kiki_cfg = EchoraKikiConfig(
                model_dir=self.cfg.lyrics.echora_kiki_model_dir,
                python_executable=self.cfg.lyrics.echora_kiki_python,
                language=meta.language,
                device=self.cfg.align.device,
                threads=self.cfg.lyrics.echora_kiki_threads,
            )
            runner = self.phase13_runner if callable(self.phase13_runner) else None
            with self._step("Transcribing vocals with Phase 13 echora-kiki"):
                res = run_echora_kiki_transcription(
                    stems.vocals,
                    kiki_cfg,
                    transcript_runner=runner,  # type: ignore[arg-type]
                )
            lrc_text = format_echora_kiki_lrc(res.segments)
            path = song.write_lyrics(lrc_text, "lrc", "asr:echora-kiki")
            lyr = load_lyrics_file(path, "asr:echora-kiki")
            self._done(
                "lyrics",
                f"{len(lyr.lines)} synced lines transcribed (echora-kiki) — please proof-read {path.name}",
            )
            return lyr

        from deepcuts.stages.lyrics.asr import transcribe

        with self._step("Transcribing vocals (no lyrics found anywhere)"):
            text = transcribe(
                stems.vocals,
                meta.language,
                resolve_device(self.cfg.align.device),
                self.cfg.lyrics.asr_model,
            )
        path = song.write_lyrics(text, "txt", "asr:whisperx")
        lyr = load_lyrics_file(path, "asr:whisperx")
        self._done("lyrics", f"{len(lyr.lines)} lines transcribed — please proof-read {path.name}")
        return lyr

    def gemini_lyrics(self, song: SongDir, stems: StemSet, draft: Lyrics | None = None) -> Lyrics:
        """Audio-verify or transcribe lyrics from vocals.wav using Gemini (AI Studio)."""
        self._guard_holdout(song)
        if (
            draft is not None
            and song.alignment_path.exists()
            and not self.forced("ear_verified")
            and song.load_alignment().ear_verified
        ):
            self._done("lyrics", f"{len(draft.lines)} lines [ear-verified locked]", cached=True)
            return draft
        from deepcuts.stages.lyrics.gemini import transcribe_or_verify_lyrics

        mode = self.cfg.lyrics.mode
        if mode not in ("verify", "transcribe"):
            mode = "verify" if draft is not None else "transcribe"
        meta = song.load_meta()
        draft_text: str | None = None
        if mode == "verify" and draft is not None and draft.path and draft.path.exists():
            draft_text = draft.path.read_text(encoding="utf-8")
            backup = song.root / f"lyrics.official{draft.path.suffix}"
            if not backup.exists():
                backup.write_text(draft_text, encoding="utf-8")

        label = (
            "Verifying lyrics against vocals (Gemini)"
            if mode == "verify"
            else "Transcribing vocals (Gemini)"
        )
        with self._step(label):
            content, kind, source = transcribe_or_verify_lyrics(
                stems.vocals,
                meta,
                mode=mode,  # type: ignore[arg-type]
                draft_lyrics=draft_text,
                model=self.cfg.lyrics.gemini_model,
                api_key_env=self.cfg.lyrics.gemini_api_key_env,
            )
        path = song.write_lyrics(content, kind, source)
        lyr = load_lyrics_file(path, source)
        self._done("lyrics", f"{len(lyr.lines)} lines via {source}")
        return lyr

    def fill_uncovered_lyrics(
        self, song: SongDir, stems: StemSet, lyrics: Lyrics, aln: Alignment
    ) -> Lyrics | None:
        """Closed-loop 2nd-pass Gemini check over >=2.3s uncovered loud vocal spans."""
        if aln.ear_verified and not self.forced("ear_verified"):
            return None
        from deepcuts.evals import find_uncovered_vocal_windows
        from deepcuts.stages.lyrics.gemini import fill_uncovered_vocal_spans

        if not lyrics.path or not lyrics.path.exists():
            return None
        windows = find_uncovered_vocal_windows(
            stems.vocals,
            aln.lines,
            non_vocal_spans=aln.non_vocal_spans,
            lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
            backing_wav=stems.backing if (stems.backing and stems.backing.exists()) else None,
        )
        if not windows:
            return None
        cur_text = lyrics.path.read_text(encoding="utf-8")
        bleed_spans: list[tuple[float, float]] = list(aln.non_vocal_spans)
        with self._step(f"Checking {len(windows)} uncovered vocal span(s) (Gemini 2nd pass)"):
            updated_lrc, added = fill_uncovered_vocal_spans(
                stems.vocals,
                song.load_meta(),
                windows,
                cur_text,
                model=self.cfg.lyrics.gemini_model,
                api_key_env=self.cfg.lyrics.gemini_api_key_env,
                bleed_spans_out=bleed_spans,
                mix_wav=song.audio if song.audio.exists() else None,
                instrumental_wav=stems.instrumental if stems.instrumental.exists() else None,
                lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
                backing_wav=stems.backing if (stems.backing and stems.backing.exists()) else None,
            )
        if bleed_spans != aln.non_vocal_spans:
            aln.non_vocal_spans = bleed_spans
            song.save_alignment(aln)
        base_src = (song.lyrics_source() or "gemini:verify").removesuffix(":filled")
        new_src = f"{base_src}:filled"
        if added <= 0:
            song.write_lyrics(cur_text, "lrc" if lyrics.synced else "txt", new_src)
            return None
        path = song.write_lyrics(updated_lrc, "lrc", new_src)
        lyr = load_lyrics_file(path, new_src)
        self._done("lyrics+", f"recovered {added} missed vocal line(s) across uncovered spans")
        return lyr

    def align(self, song: SongDir, lyrics: Lyrics, stems: StemSet) -> Alignment:
        self._guard_holdout(song)
        if song.alignment_path.exists() and not self.forced("ear_verified"):
            existing = song.load_alignment()
            if existing.ear_verified:
                self._done(
                    "align",
                    f"{existing.aligner}/{existing.strategy} [ear-verified locked]",
                    cached=True,
                )
                return existing
        meta = song.load_meta()
        stem = alignment_stem(stems, self.cfg.align)
        params: dict[str, object] = {
            "align": self.cfg.align.model_dump(mode="json"),
            "language": meta.language,
        }
        fp_inputs: list[Path | None] = [lyrics.path, stem]
        acfg_fp = self.cfg.align
        if acfg_fp.use_phase13_gap_reconciler and not acfg_fp.use_phase12_singing_aligner:
            from deepcuts.errors import DeepcutsError

            raise DeepcutsError(
                "align.use_phase13_gap_reconciler requires align.use_phase12_singing_aligner=True."
            )
        if acfg_fp.use_phase12_singing_aligner:
            from deepcuts.errors import DeepcutsError

            if _effective_use_phase105(acfg_fp) or any(
                bool(getattr(acfg_fp, fn, False))
                for fn in _CONFLICTING_TIMING_REFINER_OR_LATTICE_FLAGS
                if fn != "use_phase12_singing_aligner"
            ):
                raise DeepcutsError(
                    "Mutually exclusive alignment timing flags enabled simultaneously: "
                    "do not combine use_phase12_singing_aligner with Phase 9.1..11.3 refiners/lattices."
                )
        if acfg_fp.use_phase93_sequence_selector:
            from deepcuts.acoustic_signals import compute_song_stem_sha256s
            from deepcuts.phase92_contract import load_phase92_bundle
            from deepcuts.phase93_contract import load_phase93_bundle, validate_phase93_config

            validate_phase93_config(acfg_fp)
            repo_root_93 = Path(__file__).resolve().parents[2]
            ref92_fp = Path(acfg_fp.phase92_refiner_model)
            if not ref92_fp.is_absolute():
                ref92_fp = repo_root_93 / ref92_fp
            load_phase92_bundle(ref92_fp)
            ref93_fp = Path(acfg_fp.phase93_selector_model)
            if not ref93_fp.is_absolute():
                ref93_fp = repo_root_93 / ref93_fp
            load_phase93_bundle(ref93_fp)
            params["phase93_stem_sha256s"] = compute_song_stem_sha256s(
                song.root, lead_wav_override=stems.lead, backing_wav_override=stems.backing
            )
        elif acfg_fp.use_phase92_learned_refiner:
            from deepcuts.acoustic_signals import compute_song_stem_sha256s
            from deepcuts.phase92_contract import load_phase92_bundle, validate_phase92_config

            validate_phase92_config(acfg_fp)
            ref92_fp = Path(acfg_fp.phase92_refiner_model)
            if not ref92_fp.is_absolute():
                ref92_fp = Path(__file__).resolve().parents[2] / ref92_fp
            load_phase92_bundle(ref92_fp)
            params["phase92_stem_sha256s"] = compute_song_stem_sha256s(
                song.root, lead_wav_override=stems.lead, backing_wav_override=stems.backing
            )
        if (
            acfg_fp.use_selector
            or acfg_fp.use_phrase_repair
            or acfg_fp.use_dual_lane_alignment
            or acfg_fp.use_phase59_recipe
            or acfg_fp.use_phase621_production_recipe
            or acfg_fp.use_phase622_early_onset_and_seam_fusion
            or acfg_fp.use_phase91_learned_refiner
            or acfg_fp.use_phase92_learned_refiner
            or acfg_fp.use_phase93_sequence_selector
            or acfg_fp.use_phase94_seam_selector
            or acfg_fp.use_phase95_endpoint_chooser
            or acfg_fp.use_phase96_acoustic_stem_chooser
            or acfg_fp.use_phase97_joint_span_seam_viterbi
            or acfg_fp.use_phase98_clean_evidence_viterbi
            or acfg_fp.use_phase99_connected_phrase_optimizer
            or acfg_fp.use_phase101_mbr_lattice
            or acfg_fp.use_phase103_dedup_max_marginal
            or acfg_fp.use_phase104_lineage_coherence
            or acfg_fp.use_phase105_zero_encoder_damping
            or acfg_fp.use_phase113_symmetric_backbone
            or acfg_fp.use_phase12_singing_aligner
            or acfg_fp.use_mixed_performance_lattice
        ):
            repo_root_fp = Path(__file__).resolve().parents[2]
            if stems.lead and stems.lead.exists():
                fp_inputs.append(stems.lead)
            if stems.backing and stems.backing.exists():
                fp_inputs.append(stems.backing)
            if stems.instrumental and stems.instrumental.exists():
                fp_inputs.append(stems.instrumental)
            if stem != stems.vocals and stems.vocals.exists():
                fp_inputs.append(stems.vocals)
            if acfg_fp.use_selector:
                sp = Path(acfg_fp.selector_model)
                fp_inputs.append(sp if sp.is_absolute() else (repo_root_fp / sp))
            if acfg_fp.use_phase91_learned_refiner:
                rp91 = Path(acfg_fp.learned_refiner_model)
                fp_inputs.append(rp91 if rp91.is_absolute() else (repo_root_fp / rp91))
            if acfg_fp.use_phase92_learned_refiner or acfg_fp.use_phase93_sequence_selector:
                rp92 = Path(acfg_fp.phase92_refiner_model)
                fp_inputs.append(rp92 if rp92.is_absolute() else (repo_root_fp / rp92))
            if acfg_fp.use_phase93_sequence_selector:
                rp93 = Path(acfg_fp.phase93_selector_model)
                fp_inputs.append(rp93 if rp93.is_absolute() else (repo_root_fp / rp93))
                from deepcuts.sequence_selector import compute_sequence_selector_code_sha256

                params["sequence_selector_code_sha256"] = compute_sequence_selector_code_sha256()
            if (
                acfg_fp.use_phase91_learned_refiner
                or acfg_fp.use_phase92_learned_refiner
                or acfg_fp.use_phase93_sequence_selector
            ):
                from deepcuts.learned_refiner import compute_learned_refiner_code_sha256

                params["learned_refiner_code_sha256"] = compute_learned_refiner_code_sha256()
            if acfg_fp.use_phase94_seam_selector:
                rp94 = Path(acfg_fp.phase94_selector_model)
                fp_inputs.append(rp94 if rp94.is_absolute() else (repo_root_fp / rp94))
                from deepcuts.seam_sequence_selector import (
                    compute_seam_sequence_selector_code_sha256,
                )

                params["seam_selector_code_sha256"] = compute_seam_sequence_selector_code_sha256()
            if acfg_fp.use_phase95_endpoint_chooser:
                rp95 = Path(acfg_fp.phase95_chooser_model)
                fp_inputs.append(rp95 if rp95.is_absolute() else (repo_root_fp / rp95))
                from deepcuts.endpoint_chooser import compute_endpoint_chooser_code_sha256

                params["endpoint_chooser_code_sha256"] = compute_endpoint_chooser_code_sha256()
            if (
                acfg_fp.use_phase96_acoustic_stem_chooser
                or acfg_fp.use_phase97_joint_span_seam_viterbi
            ):
                rp96 = Path(acfg_fp.phase96_chooser_model)
                fp_inputs.append(rp96 if rp96.is_absolute() else (repo_root_fp / rp96))
                from deepcuts.acoustic_stem_chooser import compute_acoustic_stem_chooser_code_sha256

                params["acoustic_stem_chooser_code_sha256"] = (
                    compute_acoustic_stem_chooser_code_sha256()
                )
            if acfg_fp.use_phase97_joint_span_seam_viterbi:
                rp97 = Path(acfg_fp.phase97_viterbi_model)
                fp_inputs.append(rp97 if rp97.is_absolute() else (repo_root_fp / rp97))
                from deepcuts.joint_span_seam_viterbi import compute_joint_span_seam_code_sha256

                params["joint_span_seam_code_sha256"] = compute_joint_span_seam_code_sha256()
            if (
                acfg_fp.use_phase98_clean_evidence_viterbi
                or acfg_fp.use_phase99_connected_phrase_optimizer
            ):
                rp98 = Path(acfg_fp.phase98_viterbi_model)
                fp_inputs.append(rp98 if rp98.is_absolute() else (repo_root_fp / rp98))
                from deepcuts.clean_evidence_viterbi import (
                    compute_clean_evidence_viterbi_code_sha256,
                )

                params["clean_evidence_viterbi_code_sha256"] = (
                    compute_clean_evidence_viterbi_code_sha256()
                )
            if acfg_fp.use_phase99_connected_phrase_optimizer:
                rp99 = Path(acfg_fp.phase99_phrase_model)
                fp_inputs.append(rp99 if rp99.is_absolute() else (repo_root_fp / rp99))
                from deepcuts.connected_phrase_optimizer import (
                    compute_connected_phrase_code_sha256,
                )

                params["connected_phrase_code_sha256"] = compute_connected_phrase_code_sha256()
            if acfg_fp.use_phase101_mbr_lattice:
                rp101 = Path(acfg_fp.phase101_mbr_lattice_model)
                fp_inputs.append(rp101 if rp101.is_absolute() else (repo_root_fp / rp101))
                from deepcuts.phase101_mbr_lattice import (
                    compute_phase101_mbr_lattice_code_sha256,
                )

                params["phase101_mbr_lattice_code_sha256"] = (
                    compute_phase101_mbr_lattice_code_sha256()
                )
            if acfg_fp.use_phase103_dedup_max_marginal:
                rp103 = Path(acfg_fp.phase103_dedup_max_marginal_model)
                fp_inputs.append(rp103 if rp103.is_absolute() else (repo_root_fp / rp103))
                from deepcuts.phase103_dedup_max_marginal import (
                    compute_phase103_dedup_max_marginal_code_sha256,
                )

                params["phase103_dedup_max_marginal_code_sha256"] = (
                    compute_phase103_dedup_max_marginal_code_sha256()
                )
            if acfg_fp.use_phase104_lineage_coherence:
                rp104 = Path(acfg_fp.phase104_lineage_coherence_model)
                fp_inputs.append(rp104 if rp104.is_absolute() else (repo_root_fp / rp104))
                from deepcuts.phase104_anchorfree_lineage_coherence import (
                    compute_phase104_lineage_coherence_code_sha256,
                )

                params["phase104_lineage_coherence_code_sha256"] = (
                    compute_phase104_lineage_coherence_code_sha256()
                )
            if _effective_use_phase105(acfg_fp):
                rp105 = Path(acfg_fp.phase105_zero_encoder_damping_model)
                fp_inputs.append(rp105 if rp105.is_absolute() else (repo_root_fp / rp105))
                from deepcuts.phase105_zero_encoder_damping import (
                    compute_phase105_zero_encoder_damping_code_sha256,
                )

                params["phase105_zero_encoder_damping_code_sha256"] = (
                    compute_phase105_zero_encoder_damping_code_sha256()
                )
            if acfg_fp.use_phase113_symmetric_backbone:
                rp105_113 = Path(acfg_fp.phase105_zero_encoder_damping_model)
                fp_inputs.append(
                    rp105_113 if rp105_113.is_absolute() else (repo_root_fp / rp105_113)
                )
                rp113 = Path(acfg_fp.phase113_symmetric_backbone_model)
                fp_inputs.append(rp113 if rp113.is_absolute() else (repo_root_fp / rp113))
                from deepcuts.phase113_symmetric_backbone import (
                    compute_phase113_transitive_code_sha256,
                )

                params["phase113_transitive_code_sha256"] = (
                    compute_phase113_transitive_code_sha256()
                )
            if acfg_fp.use_phase12_singing_aligner:
                if song.audio.exists():
                    fp_inputs.append(song.audio)
                from deepcuts.phase12_singing_aligner import (
                    compute_phase12_singing_aligner_code_sha256,
                )

                params["phase12_singing_aligner_code_sha256"] = (
                    compute_phase12_singing_aligner_code_sha256()
                )
                if acfg_fp.phase12_enable_pillar_b:
                    from deepcuts.phase111_release_physics import (
                        compute_phase111_release_physics_code_sha256,
                    )

                    params["phase111_release_physics_code_sha256"] = (
                        compute_phase111_release_physics_code_sha256()
                    )
                if acfg_fp.use_phase13_gap_reconciler:
                    from deepcuts.phase13_singing_transcriber import (
                        compute_phase13_singing_transcriber_code_sha256,
                    )

                    params["phase13_singing_transcriber_code_sha256"] = (
                        compute_phase13_singing_transcriber_code_sha256()
                    )
            if acfg_fp.use_mixed_performance_lattice:
                from deepcuts.mixed_performance_lattice import (
                    compute_mixed_performance_lattice_code_sha256,
                )

                params["mixed_performance_lattice_code_sha256"] = (
                    compute_mixed_performance_lattice_code_sha256()
                )
            if (
                acfg_fp.use_phase95_endpoint_chooser
                or acfg_fp.use_phase96_acoustic_stem_chooser
                or acfg_fp.use_phase97_joint_span_seam_viterbi
                or acfg_fp.use_phase98_clean_evidence_viterbi
                or acfg_fp.use_phase99_connected_phrase_optimizer
                or acfg_fp.use_phase101_mbr_lattice
                or acfg_fp.use_phase103_dedup_max_marginal
                or acfg_fp.use_phase104_lineage_coherence
                or acfg_fp.use_phase105_zero_encoder_damping
                or acfg_fp.use_phase113_symmetric_backbone
            ):
                snap_fp = song.root / "alignment.oneshot_snapshot.json"
                if snap_fp.exists():
                    fp_inputs.append(snap_fp)
        fp = fingerprint(fp_inputs, params)
        if (
            not self.forced("align")
            and song.is_fresh("align", fp)
            and song.alignment_path.exists()
            and (
                not acfg_fp.use_mixed_performance_lattice
                or (song.root / "official_provenance.json").exists()
            )
        ):
            aln = song.load_alignment()
            self._done("align", f"{aln.aligner}/{aln.strategy}", cached=True)
            if self.cfg.singer_attribution.enabled and not song.singer_attribution_path.exists():
                self.attribute_singers(song, stems, aln)
            return aln

        mpl_res = None
        mpl_note = ""
        self._last_mpl_cohere_full_doc: dict[str, object] | None = None
        if self.cfg.align.use_mixed_performance_lattice:
            lyrics, mpl_res, mpl_note = self._resolve_optional_mixed_performance_lattice(
                song, lyrics, stems, stem
            )
            if mpl_res is not None and not lyrics.lines:
                aln = Alignment(
                    lines=mpl_res.lines,
                    aligner=f"{self.cfg.align.aligner}+mixed_performance_lattice",
                    stem=stem.name,
                    strategy=self.cfg.align.strategy,
                )
                aln = self._finalize_mixed_performance_alignment(song, stems, aln, mpl_res)
                aln.clear_ear_verified()
                song.save_alignment(aln)
                song.mark("align", fp)
                self._done("align", f"{aln.aligner}/{aln.strategy}{mpl_note}")
                if self.cfg.singer_attribution.enabled:
                    self.attribute_singers(song, stems, aln)
                return aln
        if self.cfg.align.use_phase12_singing_aligner:
            aln, p12_note = self._run_phase12_singing_alignment(
                song,
                meta,
                lyrics,
                stems,
                stem,
            )
            repair_note = p12_note
            if mpl_res is not None:
                aln = self._finalize_mixed_performance_alignment(song, stems, aln, mpl_res)
                repair_note += mpl_note
            aln.clear_ear_verified()
            song.save_alignment(aln)
            song.mark("align", fp)
            self._done("align", f"{aln.aligner}/{aln.strategy}{repair_note}")
            if self.cfg.singer_attribution.enabled:
                self.attribute_singers(song, stems, aln)
            return aln
        if self.cfg.align.use_selector:
            from deepcuts.acoustic_signals import (
                compute_song_stem_sha256s,
                extract_label_free_acoustic_profile,
            )
            from deepcuts.candidates import generate_song_line_candidates
            from deepcuts.corrections import build_song_alignment_snapshot
            from deepcuts.errors import DeepcutsError
            from deepcuts.selector import FrozenSelectorBundle, build_multi_candidate_song_graph

            sel_p = Path(self.cfg.align.selector_model)
            if not sel_p.is_absolute():
                sel_p = Path(__file__).resolve().parents[2] / sel_p
            frozen_bundle, bundle_sha = FrozenSelectorBundle.load(sel_p, verify_code_sha=True)

            cold_lyr = lyrics.model_copy(deep=True)
            for cln in cold_lyr.lines:
                cln.anchor = None
                cln.anchor_end = None
            has_mach_anc = any(ln.anchor is not None for ln in lyrics.lines)

            with self._step(
                f"Aligning COLD candidate to {stem.name} ({self.cfg.align.aligner} + Phase 4.25 selector)"
            ):
                cold_aln = run_alignment(
                    meta.model_copy(deep=True),
                    cold_lyr,
                    stems.model_copy(deep=True),
                    self.cfg,
                )
            if has_mach_anc:
                with self._step(
                    f"Aligning ANCHORED candidate to {stem.name} ({self.cfg.align.aligner} + Phase 4.25 selector)"
                ):
                    anc_aln = run_alignment(
                        meta.model_copy(deep=True),
                        lyrics.model_copy(deep=True),
                        stems.model_copy(deep=True),
                        self.cfg,
                    )
            else:
                anc_aln = cold_aln.model_copy(deep=True)

            needs_post_recipe = self._should_run_post_selector_recipe(
                song,
                aln_lines=cold_aln.lines,
                stem_name=cold_aln.stem,
                precomputed_full_doc=self._last_mpl_cohere_full_doc,
            )
            ctc_flag = True if needs_post_recipe else None
            with self._step("Extracting 20ms SwiftF0 acoustic profile & 4.1A-D candidates"):
                prof = extract_label_free_acoustic_profile(
                    song.root,
                    stem_name=cold_aln.stem,
                    use_f0=True,
                    use_ctc_posteriors=ctc_flag,
                )
                if prof is None or prof.num_frames == 0:
                    raise DeepcutsError(
                        f"Acoustic feature extraction produced empty profile for {song.name!r}"
                    )
                if prof.f0_source != "swift_f0":
                    raise DeepcutsError(
                        f"Silent F0 backend substitution forbidden for {song.name!r}: "
                        f"expected 'swift_f0', got {prof.f0_source!r}"
                    )
                back_prof = (
                    extract_label_free_acoustic_profile(
                        song.root,
                        stem_name="backing.wav",
                        use_f0=False,
                        use_ctc_posteriors=ctc_flag,
                    )
                    if (stems.backing and stems.backing.exists())
                    else None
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
                    song.name,
                    pools,
                    prof,
                    has_machine_anchors=has_mach_anc,
                )
                sel_res = frozen_bundle.selector.predict(m_graph, prof)
                if sel_res.overlaps > 0:
                    raise DeepcutsError(
                        f"Two-stage selector produced {sel_res.overlaps} overlap(s) on {song.name}"
                    )
            aln = Alignment(
                lines=sel_res.selected_lines,
                aligner=f"{cold_aln.aligner}+two_stage_selector",
                stem=cold_aln.stem,
                strategy="two_stage_k_selector",
                lrc_offset=anc_aln.lrc_offset,
                non_vocal_spans=anc_aln.non_vocal_spans or cold_aln.non_vocal_spans,
                compute_backend=cold_aln.compute_backend,
            )
            src_counts: dict[str, int] = {}
            for s in sel_res.chosen_sources:
                src_counts[s] = src_counts.get(s, 0) + 1
            src_summary = ", ".join(f"{k}:{v}" for k, v in sorted(src_counts.items()))
            snapshot_path = song.root / "alignment.oneshot_snapshot.json"
            if (
                not snapshot_path.exists()
                or self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    sel_res.selected_lines,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )[0]
                is None
            ):
                s1_idxs, _, _, _, _ = frozen_bundle.selector.evaluate_gate_masks_and_potentials(
                    m_graph, prof
                )
                s1_parent_srcs = [
                    ("anchored" if ci == 1 else "cold") if has_mach_anc else "cold"
                    for ci in s1_idxs
                ]
                snap = build_song_alignment_snapshot(
                    song=song.name,
                    artist=meta.artist,
                    cold_lines=cold_aln.lines,
                    anchored_lines=anc_aln.lines,
                    selected_lines=sel_res.selected_lines,
                    chosen_sources=list(sel_res.chosen_sources),
                    candidate_pools=pools,
                    has_machine_anchors=has_mach_anc,
                    selector_bundle_sha256=bundle_sha,
                    selector_pipeline_code_sha256=frozen_bundle.selector_pipeline_code_sha256,
                    stage1_parent_sources=s1_parent_srcs,
                    stem_sha256s=compute_song_stem_sha256s(song.root),
                    baseline_note="Automatic pre-review Pipeline.align selector snapshot",
                )
                snapshot_path.write_text(snap.model_dump_json(indent=2) + "\n", encoding="utf-8")
            repair_note = ""
            if needs_post_recipe:
                try:
                    aln, repair_note = self._apply_canonical_phase59_recipe(
                        song,
                        stems,
                        aln,
                        prof=prof,
                        precomputed_full_doc=self._last_mpl_cohere_full_doc,
                        allow_offline_fallback=not self._has_explicit_post_selector_request(),
                    )
                except _DefaultPostRecipeUnavailable:
                    repair_note = ""
            else:
                if self.cfg.align.use_phrase_repair:
                    aln, repair_note = self._apply_optional_phrase_repair(
                        song,
                        aln,
                        prof=prof,
                        precomputed_full_doc=self._last_mpl_cohere_full_doc,
                    )
                if self.cfg.align.use_dual_lane_alignment:
                    aln, dl_note = self._apply_optional_dual_lane_alignment(song, stems, aln)
                    repair_note += dl_note
            if mpl_res is not None:
                aln = self._finalize_mixed_performance_alignment(song, stems, aln, mpl_res)
                repair_note += mpl_note
            aln.clear_ear_verified()
            song.save_alignment(aln)
            song.mark("align", fp)
            self._done(
                "align",
                f"{aln.aligner}/{aln.strategy} ({m_graph.total_candidates} cands -> {src_summary}, bundle={bundle_sha[:10]}){repair_note}",
            )
            return aln
        with self._step(f"Aligning lyrics to {stem.name} ({self.cfg.align.aligner})"):
            aln = run_alignment(meta, lyrics, stems, self.cfg)
        repair_note = ""
        if self._should_run_post_selector_recipe(
            song,
            aln_lines=aln.lines,
            stem_name=aln.stem,
            precomputed_full_doc=self._last_mpl_cohere_full_doc,
        ):
            try:
                aln, repair_note = self._apply_canonical_phase59_recipe(
                    song,
                    stems,
                    aln,
                    prof=None,
                    precomputed_full_doc=self._last_mpl_cohere_full_doc,
                    allow_offline_fallback=not self._has_explicit_post_selector_request(),
                )
            except _DefaultPostRecipeUnavailable:
                repair_note = ""
        else:
            if self.cfg.align.use_phrase_repair:
                aln, repair_note = self._apply_optional_phrase_repair(
                    song,
                    aln,
                    prof=None,
                    precomputed_full_doc=self._last_mpl_cohere_full_doc,
                )
            if self.cfg.align.use_dual_lane_alignment:
                aln, dl_note = self._apply_optional_dual_lane_alignment(song, stems, aln)
                repair_note += dl_note
        if mpl_res is not None:
            aln = self._finalize_mixed_performance_alignment(song, stems, aln, mpl_res)
            repair_note += mpl_note
        aln.clear_ear_verified()
        song.save_alignment(aln)
        song.mark("align", fp)
        detail = f"{aln.aligner}/{aln.strategy}{repair_note}"
        if aln.lrc_offset:
            detail += f", LRC was {aln.lrc_offset:+.2f}s off your audio (corrected)"
        self._done("align", detail)
        if self.cfg.singer_attribution.enabled:
            self.attribute_singers(song, stems, aln)
        return aln

    def _run_phase12_singing_alignment(
        self,
        song: SongDir,
        meta: Any,
        lyrics: Lyrics,
        stems: StemSet,
        stem: Path,
    ) -> tuple[Alignment, str]:
        """Run Phase 12 full-mix singing-trained forced alignment + optional frozen Pillar B."""
        from deepcuts.phase12_singing_aligner import (
            Phase12SingingAlignerConfig,
            run_phase12_singing_aligner,
        )

        acfg = self.cfg.align
        mix_audio = song.audio if song.audio.exists() else stem
        p12_cfg = Phase12SingingAlignerConfig(
            model_dir=acfg.phase12_singing_model_dir,
            fusion=acfg.phase12_singing_fusion,
            fusion_model=acfg.phase12_singing_fusion_model,
            python_executable=acfg.phase12_singing_python,
            lid_model=acfg.phase12_singing_lid_model,
            language=meta.language,
            device=acfg.device,
            enable_pillar_b=acfg.phase12_enable_pillar_b,
            enable_lane_background_head=acfg.phase12_enable_lane_background_head,
            consensus_mode=acfg.phase12_consensus_mode,
            secondary_model_dir=acfg.phase12_secondary_model_dir,
            w2vbert_model_dir=acfg.phase12_w2vbert_model_dir,
            enable_vocable_guard=acfg.phase12_enable_vocable_guard,
            enable_clean_stem_tail_trim=acfg.phase12_enable_clean_stem_tail_trim,
            enable_crush_seam_rescue=acfg.phase12_enable_crush_seam_rescue,
            enable_clean_stem_secondary=acfg.phase12_enable_clean_stem_secondary,
            enable_singing_held_note_extender=acfg.phase12_enable_singing_held_note_extender,
        )

        prof = None
        lead_db = None
        back_db = None
        stem_fs = 0.05
        need_prof = (
            acfg.phase12_enable_pillar_b
            or acfg.phase12_enable_vocable_guard
            or acfg.phase12_enable_clean_stem_tail_trim
            or acfg.phase12_consensus_mode != "off"
        )
        if need_prof and stems.vocals.exists():
            try:
                from deepcuts.acoustic_signals import extract_label_free_acoustic_profile

                prof = extract_label_free_acoustic_profile(
                    song.root,
                    stem_name="vocals.wav",
                    use_f0=True,
                    use_ctc_posteriors=acfg.phase12_enable_pillar_b,
                )
            except Exception:
                prof = None
            if (
                prof is not None
                and stems.lead
                and stems.lead.exists()
                and stems.backing
                and stems.backing.exists()
            ):
                try:
                    from deepcuts.stages.align.islands import extract_vocal_features

                    lf = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    lead_db, back_db, stem_fs = lf.levels_db, bf.levels_db, lf.frame_s
                except Exception:
                    lead_db, back_db = None, None

        sec_vocals = stems.vocals if stems.vocals.exists() else None
        runner = self.phase12_runner if callable(self.phase12_runner) else None
        with self._step(f"Aligning lyrics to {mix_audio.name} (Phase 12 singing backbone)"):
            p12_res = run_phase12_singing_aligner(
                mix_audio,
                lyrics.lines,
                duration_s=float(meta.duration),
                config=p12_cfg,
                profile=prof,
                secondary_audio_path=sec_vocals,
                lead_levels_db=lead_db,
                backing_levels_db=back_db,
                stem_frame_s=stem_fs,
                span_runner=runner,  # type: ignore[arg-type]
            )

        p13_note = ""
        if acfg.use_phase13_gap_reconciler:
            import json as _p13_json

            from deepcuts.phase13_singing_transcriber import (
                EchoraKikiConfig,
                compute_vocal_rms_db_frames,
                reconcile_official_lyrics_with_echora_kiki,
                run_echora_kiki_transcription,
            )

            kiki_audio = stems.vocals if stems.vocals.exists() else mix_audio
            kiki_cfg = EchoraKikiConfig(
                model_dir=self.cfg.lyrics.echora_kiki_model_dir,
                python_executable=self.cfg.lyrics.echora_kiki_python,
                language=meta.language,
                device=acfg.device,
                threads=self.cfg.lyrics.echora_kiki_threads,
            )
            p13_runner = self.phase13_runner if callable(self.phase13_runner) else None
            with self._step("Checking uncovered singing gaps (Phase 13 echora-kiki)"):
                kiki_res = run_echora_kiki_transcription(
                    kiki_audio,
                    kiki_cfg,
                    transcript_runner=p13_runner,  # type: ignore[arg-type]
                )
            rms_db = compute_vocal_rms_db_frames(kiki_audio) if p13_runner is None else None
            rec = reconcile_official_lyrics_with_echora_kiki(
                lyrics.lines,
                p12_res.lines,
                kiki_res.segments,
                vocal_rms_db=rms_db,
            )
            (song.root / "phase13_reconciliation_report.json").write_text(
                _p13_json.dumps(rec.to_report_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if rec.recovered_gaps:
                with self._step(
                    f"Re-aligning with {len(rec.recovered_gaps)} recovered Phase 13 gap line(s)"
                ):
                    p12_res = run_phase12_singing_aligner(
                        mix_audio,
                        rec.lines,
                        duration_s=float(meta.duration),
                        config=p12_cfg,
                        profile=prof,
                        secondary_audio_path=sec_vocals,
                        precomputed_w2vbert_bundle=p12_res.w2vbert_bundle,
                        lead_levels_db=lead_db,
                        backing_levels_db=back_db,
                        stem_frame_s=stem_fs,
                        span_runner=runner,  # type: ignore[arg-type]
                    )
                p13_note = f" + phase13_gaps:{len(rec.recovered_gaps)}"

        uncovered_spans: list[tuple[float, float]] = []
        if stems.vocals.exists():
            try:
                from deepcuts.evals import find_uncovered_vocal_windows

                uncovered_wins = find_uncovered_vocal_windows(
                    stems.vocals,
                    p12_res.lines,
                    lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
                    backing_wav=(
                        stems.backing if (stems.backing and stems.backing.exists()) else None
                    ),
                )
                uncovered_spans = [(round(w[0], 2), round(w[1], 2)) for w in uncovered_wins]
            except Exception:
                uncovered_spans = []

        aln = Alignment(
            lines=p12_res.lines,
            aligner=p12_res.backend_tag,
            stem=mix_audio.name,
            strategy="singing_full_mix",
            uncovered_vocal_spans=uncovered_spans,
            compute_backend="local",
        )
        note = (
            f" + phase12[fusion:{p12_res.fusion_mode}, "
            f"consensus:{p12_res.consensus_mode_used}, "
            f"bg_lane:{int(p12_res.used_lane_background_head)}, "
            f"pb:{p12_res.pillar_b_edits_count}, "
            f"sing_hold:{int(p12_res.consensus_stats.get('sing_hold_edits', 0))}, "
            f"interp:{p12_res.interpolated_words_count}]"
            f"{p13_note}"
        )
        return (aln, note)

    def _has_explicit_post_selector_request(self) -> bool:
        acfg = self.cfg.align
        eff_p105 = _effective_use_phase105(acfg)
        explicit_other = bool(
            acfg.use_phase59_recipe
            or acfg.use_phase621_production_recipe
            or acfg.use_phase622_early_onset_and_seam_fusion
            or acfg.use_phase72a_guarded_phrase_alts
            or acfg.use_phase72b_raw_vocal_choir_rescue
            or acfg.use_phase82a_corroborated_seam_snap
            or acfg.use_phase82b_phoneme_melisma_releases
            or acfg.use_phase91_learned_refiner
            or acfg.use_phase92_learned_refiner
            or acfg.use_phase93_sequence_selector
            or acfg.use_phase94_seam_selector
            or acfg.use_phase95_endpoint_chooser
            or acfg.use_phase96_acoustic_stem_chooser
            or acfg.use_phase97_joint_span_seam_viterbi
            or acfg.use_phase98_clean_evidence_viterbi
            or acfg.use_phase99_connected_phrase_optimizer
            or acfg.use_phase101_mbr_lattice
            or acfg.use_phase103_dedup_max_marginal
            or acfg.use_phase104_lineage_coherence
            or acfg.use_phase113_symmetric_backbone
            or acfg.use_all_line_sustained_release_repair
            or acfg.use_ungated_solo_rescue
            or acfg.use_phase59_opening_repair
        )
        return bool(explicit_other or (eff_p105 and _is_phase105_explicitly_set(acfg)))

    def _should_run_post_selector_recipe(
        self,
        song: SongDir,
        *,
        aln_lines: list[Line] | None = None,
        stem_name: str | None = None,
        precomputed_full_doc: dict[str, object] | None = None,
    ) -> bool:
        """Determine whether `Pipeline.align` should dispatch `_apply_canonical_phase59_recipe`.

        Explicit post-selector flags always dispatch (and fail closed if Cohere Nano inputs are
        unavailable). When `use_phase105_zero_encoder_damping=True` is active solely via default
        `Config()`, dispatch occurs whenever a full Cohere runner (`run_forced_windows`) or a
        SHA-verified `cohere_nano_cache.json` matching `(pcm_16k_sha256, aln_lines, model_id)` is
        present, while local/offline/mock runs without matching Cohere Nano inputs gracefully keep
        base/selector timings without crashing.
        """
        import json

        from deepcuts.acoustic_signals import resolve_alignment_vocal_pcm_16k
        from deepcuts.phrase_repair import verify_cohere_cache_entry

        acfg = self.cfg.align
        eff_p105 = _effective_use_phase105(acfg)
        if self._has_explicit_post_selector_request():
            return True
        if not eff_p105:
            return False
        if self.cohere_runner is not None:
            return bool(callable(getattr(self.cohere_runner, "run_forced_windows", None)))

        try:
            _s, _sr, _wb, psha, _rk = resolve_alignment_vocal_pcm_16k(
                song.root,
                stem_name=stem_name or "vocals.wav",
            )
        except Exception:
            return False

        if precomputed_full_doc is not None and aln_lines is not None:
            ok_pre, _ = verify_cohere_cache_entry(
                precomputed_full_doc,
                expected_pcm_16k_sha256=psha,
                expected_lines_or_tokens=aln_lines,
                expected_model_id=acfg.cohere_model_id,
            )
            if ok_pre:
                return True

        cache_path = song.root / "cohere_nano_cache.json"
        if not cache_path.is_file():
            return False
        try:
            raw_c = json.loads(cache_path.read_text(encoding="utf-8"))
            fs_doc = raw_c.get("full_song") if isinstance(raw_c, dict) else None
            if not isinstance(fs_doc, dict):
                return False
            if aln_lines is not None:
                ok_c, _ = verify_cohere_cache_entry(
                    fs_doc,
                    expected_pcm_16k_sha256=psha,
                    expected_lines_or_tokens=aln_lines,
                    expected_model_id=acfg.cohere_model_id,
                )
                return bool(ok_c)
            b_doc = fs_doc.get("cohere_boundary_10ms")
            b_lines = b_doc.get("lines") if isinstance(b_doc, dict) else None
            return isinstance(b_lines, list) and len(b_lines) > 0
        except Exception:
            return False

    def _resolve_optional_mixed_performance_lattice(
        self,
        song: SongDir,
        lyrics: Lyrics,
        stems: StemSet,
        stem: Path,
    ) -> tuple[Lyrics, Any, str]:
        """Resolve Stream-0 + Stream-1 mixed performance lattice before alignment and write
        non-rendered `official_provenance.json` sidecar metadata.
        """
        import json

        from deepcuts.acoustic_signals import (
            extract_label_free_acoustic_profile,
            resolve_alignment_vocal_pcm_16k,
        )
        from deepcuts.mixed_performance_lattice import (
            compute_mixed_performance_lattice_code_sha256,
            resolve_mixed_performance_lattice,
        )
        from deepcuts.phrase_repair import compute_cohere_cache_binding_key

        acfg = self.cfg.align
        vocals_prof = None
        if stem.exists():
            try:
                vocals_prof = extract_label_free_acoustic_profile(
                    song.root,
                    stem_name=stem.name,
                    use_f0=acfg.use_f0,
                    use_ctc_posteriors=True,
                )
            except Exception:
                vocals_prof = None
        lead_prof = None
        if stems.lead and stems.lead.exists():
            try:
                lead_prof = extract_label_free_acoustic_profile(
                    song.root,
                    stem_name="lead.wav",
                    use_f0=acfg.use_f0,
                    use_ctc_posteriors=False,
                )
            except Exception:
                lead_prof = None
        backing_prof = None
        if stems.backing and stems.backing.exists():
            try:
                backing_prof = extract_label_free_acoustic_profile(
                    song.root,
                    stem_name="backing.wav",
                    use_f0=False,
                    use_ctc_posteriors=True,
                )
            except Exception:
                backing_prof = None

        asr_doc: dict[str, object] | None = None
        if stem.exists():
            try:
                _samps, _sr, wbytes, psha, _rkind = resolve_alignment_vocal_pcm_16k(
                    song.root, stem_name=stem.name
                )
            except Exception:
                wbytes, psha = b"", ""

            cache_path = song.root / "cohere_nano_cache.json"
            if cache_path.exists() and (not self.forced("align") or self.cohere_runner is None):
                try:
                    raw_c = json.loads(cache_path.read_text(encoding="utf-8"))
                    if isinstance(raw_c, dict):
                        fs_doc = raw_c.get("full_song")
                        if isinstance(fs_doc, dict):
                            rec_psha = str(
                                fs_doc.get("pcm_16k_sha256") or raw_c.get("pcm_16k_sha256") or ""
                            )
                            if (not psha or rec_psha == psha) and isinstance(
                                fs_doc.get("cohere_verbatim_asr_10ms"), dict
                            ):
                                asr_doc = fs_doc["cohere_verbatim_asr_10ms"]  # type: ignore[assignment]
                                self._last_mpl_cohere_full_doc = fs_doc
                except Exception:
                    asr_doc = None

            if asr_doc is None and self.cohere_runner is not None and psha:
                lines_toks = [[w.text for w in ln.words] for ln in lyrics.lines]
                full_bind_sha = compute_cohere_cache_binding_key(
                    pcm_16k_sha256=psha,
                    lines_or_tokens=lines_toks,
                    model_id=acfg.cohere_model_id,
                )
                with self._step(
                    f"Extracting verbatim Free-ASR chunks for mixed performance lattice ({acfg.cohere_model_id})"
                ):
                    full_rows = self.cohere_runner.run_full_songs(  # type: ignore[attr-defined]
                        [
                            {
                                "song_key": song.name,
                                "dataset": "production_mixed_lattice",
                                "pcm_16k_sha256": psha,
                                "model_id": acfg.cohere_model_id,
                                "cache_binding_sha256": full_bind_sha,
                                "wav_16k_mono_bytes": wbytes,
                                "lines_tokens": lines_toks,
                            }
                        ]
                    )
                full_doc = dict(full_rows[0])
                full_doc.pop("wav_16k_mono_bytes", None)
                full_doc["pcm_16k_sha256"] = psha
                full_doc["model_id"] = acfg.cohere_model_id
                full_doc["cache_binding_sha256"] = full_bind_sha
                self._last_mpl_cohere_full_doc = full_doc
                if isinstance(full_doc.get("cohere_verbatim_asr_10ms"), dict):
                    asr_doc = full_doc["cohere_verbatim_asr_10ms"]  # type: ignore[assignment]
                if not cache_path.exists():
                    cache_payload = {
                        "schema_version": 1,
                        "model_id": acfg.cohere_model_id,
                        "pcm_16k_sha256": psha,
                        "full_song": full_doc,
                        "windows": [],
                    }
                    cache_path.write_text(
                        json.dumps(cache_payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

        with self._step("Resolving Stream-0 + Stream-1 mixed performance lattice"):
            mpl_res = resolve_mixed_performance_lattice(
                lyrics.lines,
                vocals_prof=vocals_prof,
                lead_prof=lead_prof,
                backing_prof=backing_prof,
                asr_chunks=asr_doc,
            )

        prov_payload = {
            "song": song.name,
            "lyrics_source": lyrics.source,
            "mixed_performance_lattice_code_sha256": compute_mixed_performance_lattice_code_sha256(),
            **mpl_res.official_provenance.to_dict(),
        }
        (song.root / "official_provenance.json").write_text(
            json.dumps(prov_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        s0_untimed = mpl_res.to_untimed_pre_alignment_lines(
            include_stream1=False,
            preserve_anchors=lyrics.synced,
        )
        updated_lyrics = lyrics.model_copy(update={"lines": s0_untimed}, deep=True)
        prov = mpl_res.official_provenance
        note = (
            f" + mixed_lattice[s0:{prov.stream0_word_count}w/{len(prov.stream0_edits)}ed, "
            f"s1:{prov.stream1_word_count}w/{len(prov.recovered_backing_events)}ev, "
            f"t6:{len(prov.admitted_uncovered_events)}, elided:{len(prov.elided_provenance)}]"
        )
        return (updated_lyrics, mpl_res, note)

    def _finalize_mixed_performance_alignment(
        self,
        song: SongDir,
        stems: StemSet,
        aln: Alignment,
        mpl_res: Any,
    ) -> Alignment:
        """Stamp explicit `role='lead'` / `acoustic_lane=0` on aligned Stream-0 lines and merge
        `backing.wav`-timed Stream-1 lines (`role='backing'`, `acoustic_lane=1`) chronologically.
        """
        from deepcuts.errors import DeepcutsError
        from deepcuts.intra_phrase_fusion import _count_explicit_lane_finite_overlaps
        from deepcuts.mixed_performance_lattice import _sanitize_explicit_lane_lines

        meta_dur = float(song.load_meta().duration) if song.meta_path.exists() else 0.0
        max_end = max(
            [
                meta_dur,
                *(
                    float(w.end)
                    for grp in (aln.lines, mpl_res.stream1_lines)
                    for ln in grp
                    for w in ln.words
                    if w.end is not None
                ),
            ],
            default=1.0,
        )
        dur_total = max(1.0, max_end)

        s0_inputs = [ln for ln in aln.lines if ln.role != "backing" and ln.words]
        s0_clean = (
            _sanitize_explicit_lane_lines(s0_inputs, lane=0, role="lead", dur_total=dur_total)
            if s0_inputs
            else []
        )
        if len(s0_clean) == len(s0_inputs):
            restored_s0: list[Line] = []
            for orig_ln, clean_ln in zip(s0_inputs, s0_clean, strict=True):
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
                restored_s0.append(clean_ln)
            s0_clean = restored_s0
        s1_clean = _sanitize_explicit_lane_lines(
            mpl_res.stream1_lines,
            lane=1,
            role="backing",
            dur_total=dur_total,
        )
        merged = sorted(
            [*s0_clean, *s1_clean],
            key=lambda ln_obj: (
                float(ln_obj.start) if ln_obj.start is not None else 0.0,
                0 if ln_obj.role != "backing" else 1,
                float(ln_obj.end) if ln_obj.end is not None else 0.0,
            ),
        )
        if _count_explicit_lane_finite_overlaps(merged) != (0, 0):
            raise DeepcutsError(
                f"Mixed performance lattice merge produced intra-lane overlaps on {song.name!r}"
            )

        uncovered_spans: list[tuple[float, float]] = list(aln.uncovered_vocal_spans or [])
        if stems.vocals.exists():
            from deepcuts.evals import find_uncovered_vocal_windows

            uncovered_wins = find_uncovered_vocal_windows(
                stems.vocals,
                merged,
                non_vocal_spans=aln.non_vocal_spans,
                lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
                backing_wav=stems.backing if (stems.backing and stems.backing.exists()) else None,
            )
            uncovered_spans = [(round(w[0], 2), round(w[1], 2)) for w in uncovered_wins]

        new_aligner = (
            aln.aligner
            if "+mixed_performance_lattice" in aln.aligner
            else f"{aln.aligner}+mixed_performance_lattice"
        )
        return aln.model_copy(
            update={
                "lines": merged,
                "aligner": new_aligner,
                "uncovered_vocal_spans": uncovered_spans,
            }
        )

    def _apply_optional_phrase_repair(
        self,
        song: SongDir,
        aln: Alignment,
        *,
        prof: object | None = None,
        precomputed_full_doc: dict[str, object] | None = None,
        allow_offline_fallback: bool = False,
    ) -> tuple[Alignment, str]:
        """Run Phase 5.7 (`P1b` + Selective `P2` + `>500ms` Review Queue + `P3` Sustained Releases)."""
        import json

        from deepcuts.acoustic_signals import (
            extract_label_free_acoustic_profile,
            resolve_alignment_vocal_pcm_16k,
        )
        from deepcuts.errors import DeepcutsError
        from deepcuts.phrase_repair import (
            build_label_free_disputed_island_windows,
            compute_cohere_cache_binding_key,
            dict_lines_to_models,
            reconcile_p1b_and_selective_p2,
            verify_cohere_cache_entry,
        )
        from deepcuts.selector import count_line_and_word_overlaps

        acfg = self.cfg.align
        samps, sr, wbytes, psha, _rkind = resolve_alignment_vocal_pcm_16k(
            song.root, stem_name=aln.stem
        )
        if prof is None:
            prof = extract_label_free_acoustic_profile(
                song.root, stem_name=aln.stem, use_f0=acfg.use_f0
            )
        if prof is None:
            raise DeepcutsError(
                f"Could not extract acoustic profile for phrase repair on {song.name!r}"
            )

        lines_toks = [[w.text for w in ln.words] for ln in aln.lines]
        full_bind_sha = compute_cohere_cache_binding_key(
            pcm_16k_sha256=psha,
            lines_or_tokens=lines_toks,
            model_id=acfg.cohere_model_id,
        )
        runner = self.cohere_runner
        cache_path = song.root / "cohere_nano_cache.json"
        cached_doc: dict[str, object] | None = None
        if precomputed_full_doc is not None:
            ok_pre, _ = verify_cohere_cache_entry(
                precomputed_full_doc,
                expected_pcm_16k_sha256=psha,
                expected_lines_or_tokens=aln.lines,
                expected_model_id=acfg.cohere_model_id,
            )
            if ok_pre:
                existing_wins: list[object] = []
                if cache_path.exists() and (not self.forced("align") or runner is None):
                    try:
                        raw_existing = json.loads(cache_path.read_text(encoding="utf-8"))
                        if isinstance(raw_existing, dict) and isinstance(
                            raw_existing.get("windows"), list
                        ):
                            existing_wins = raw_existing["windows"]
                    except Exception:
                        existing_wins = []
                cached_doc = {"full_song": precomputed_full_doc, "windows": existing_wins}
        if (
            cached_doc is None
            and cache_path.exists()
            and (not self.forced("align") or runner is None)
        ):
            try:
                raw_c = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw_c, dict) and isinstance(raw_c.get("full_song"), dict):
                    ok_c, _why = verify_cohere_cache_entry(
                        raw_c["full_song"],  # type: ignore[arg-type]
                        expected_pcm_16k_sha256=psha,
                        expected_lines_or_tokens=aln.lines,
                        expected_model_id=acfg.cohere_model_id,
                    )
                    if ok_c:
                        cached_doc = raw_c
            except Exception:
                cached_doc = None

        full_doc: dict[str, object]
        win_cache_by_bind: dict[str, dict[str, object]] = {}
        if cached_doc is not None:
            full_doc = cached_doc["full_song"]  # type: ignore[assignment]
            raw_wc = cached_doc.get("windows")
            if isinstance(raw_wc, list):
                for w_entry in raw_wc:
                    if isinstance(w_entry, dict) and isinstance(
                        w_entry.get("cache_binding_sha256"), str
                    ):
                        b_k = str(w_entry["cache_binding_sha256"])
                        if b_k in win_cache_by_bind and isinstance(
                            w_entry.get("lines_tokens"), list
                        ):
                            ok_dup, _ = verify_cohere_cache_entry(
                                w_entry,
                                expected_pcm_16k_sha256=psha,
                                expected_lines_or_tokens=w_entry["lines_tokens"],  # type: ignore[arg-type]
                                expected_model_id=acfg.cohere_model_id,
                                expected_window_start_s=float(w_entry.get("window_start_s", 0.0)),  # type: ignore[arg-type]
                                expected_window_end_s=(
                                    float(w_entry["window_end_s"])  # type: ignore[arg-type]
                                    if w_entry.get("window_end_s") is not None
                                    else None
                                ),
                            )
                            if not ok_dup:
                                continue
                        win_cache_by_bind[b_k] = w_entry
        else:
            if runner is None:
                if allow_offline_fallback:
                    raise _DefaultPostRecipeUnavailable()
                raise DeepcutsError(
                    f"No SHA-verified cohere_nano_cache.json for {song.name!r} and no active cohere_runner configured"
                )
            with self._step(
                f"Running Cohere Nano full-song forced + free-ASR pass ({acfg.cohere_model_id})"
            ):
                full_rows = runner.run_full_songs(  # type: ignore[attr-defined]
                    [
                        {
                            "song_key": song.name,
                            "dataset": "production",
                            "pcm_16k_sha256": psha,
                            "model_id": acfg.cohere_model_id,
                            "cache_binding_sha256": full_bind_sha,
                            "wav_16k_mono_bytes": wbytes,
                            "lines_tokens": lines_toks,
                        }
                    ]
                )
            full_doc = dict(full_rows[0])
            full_doc.pop("wav_16k_mono_bytes", None)
            full_doc["pcm_16k_sha256"] = psha
            full_doc["model_id"] = acfg.cohere_model_id
            full_doc["cache_binding_sha256"] = full_bind_sha

        full_nano_lines = dict_lines_to_models(
            full_doc["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
            "cohere_boundary_10ms",
        )
        asr_doc: dict[str, object] = full_doc["cohere_verbatim_asr_10ms"]  # type: ignore[assignment]
        cand_wins = build_label_free_disputed_island_windows(
            song.name,
            aln.lines,
            full_nano_lines,
            asr_doc,
            prof,
            samps,
            sr,
            psha,
            model_id=acfg.cohere_model_id,
        )

        executed_wins: list[dict[str, object]] = []

        def _run_needed_windows(needed: list[dict[str, object]]) -> list[dict[str, object]]:
            out_w: list[dict[str, object]] = []
            missing_w: list[dict[str, object]] = []
            for w_spec in needed:
                b_key = str(w_spec["cache_binding_sha256"])
                c_hit = win_cache_by_bind.get(b_key)
                if c_hit is not None:
                    ok_w, _ = verify_cohere_cache_entry(
                        c_hit,
                        expected_pcm_16k_sha256=psha,
                        expected_lines_or_tokens=w_spec["lines_tokens"],  # type: ignore[arg-type]
                        expected_model_id=acfg.cohere_model_id,
                        expected_window_start_s=float(w_spec["window_start_s"]),  # type: ignore[arg-type]
                        expected_window_end_s=float(w_spec["window_end_s"]),  # type: ignore[arg-type]
                    )
                    if ok_w:
                        out_w.append(c_hit)
                        continue
                missing_w.append(w_spec)
            if missing_w:
                if runner is None:
                    raise DeepcutsError(
                        f"Missing {len(missing_w)} selective P2 window(s) in cache for {song.name!r} and no cohere_runner configured"
                    )
                with self._step(
                    f"Running selective P2 Cohere Nano on {len(missing_w)} changed window(s)"
                ):
                    fresh_w = runner.run_forced_windows(missing_w)  # type: ignore[attr-defined]
                for w_spec, w_res in zip(missing_w, fresh_w, strict=True):
                    enriched = dict(w_res)
                    enriched.pop("wav_16k_mono_bytes", None)
                    enriched["pcm_16k_sha256"] = psha
                    enriched["model_id"] = acfg.cohere_model_id
                    enriched["cache_binding_sha256"] = w_spec["cache_binding_sha256"]
                    out_w.append(enriched)
                    win_cache_by_bind[str(w_spec["cache_binding_sha256"])] = enriched
            executed_wins.extend(out_w)
            return out_w

        bundle = reconcile_p1b_and_selective_p2(
            aln.lines,
            full_nano_lines,
            asr_doc["chunks"],  # type: ignore[arg-type]
            alignment_error=asr_doc.get("alignment_error"),  # type: ignore[arg-type]
            unaligned_words=asr_doc.get("unaligned_words"),  # type: ignore[arg-type]
            candidate_windows=cand_wins,
            window_runner=_run_needed_windows,
            profile=prof,
            mode=acfg.phrase_repair_mode,
            disagreement_review_ms=acfg.phrase_repair_disagreement_review_ms,
            use_sustained_release_repair=acfg.use_sustained_release_repair,
            include_unswitched_releases=acfg.use_all_line_sustained_release_repair,
            use_phase59_opening_repair=acfg.use_phase59_opening_repair,
        )

        primary_lines = bundle.primary_lines
        solo_rescue_cnt = 0
        if acfg.use_ungated_solo_rescue:
            from deepcuts.phrase_repair import (
                apply_ungated_suppressed_vocal_rescues,
                extract_ungated_vocals_profile,
                propose_ungated_suppressed_vocal_rescues,
            )
            from deepcuts.stages.align import find_pure_backing_choir_spans
            from deepcuts.stages.align.islands import extract_vocal_features

            st_lead = song.root / "stems" / "lead.wav"
            st_back = song.root / "stems" / "backing.wav"
            if st_lead.exists() and st_back.exists():
                lf = extract_vocal_features(st_lead, use_vad=False, use_f0=False)
                bf = extract_vocal_features(st_back, use_vad=False, use_f0=False)
                c_spans = find_pure_backing_choir_spans(lf.levels_db, bf.levels_db, lf.frame_s)
                if c_spans:
                    u_prof = extract_ungated_vocals_profile(song.root, use_f0=acfg.use_f0)
                    rescues = propose_ungated_suppressed_vocal_rescues(
                        primary_lines,
                        prof,
                        u_prof,
                        lf.levels_db,
                        lf.frame_s,
                        c_spans,
                    )
                    if rescues:
                        primary_lines = apply_ungated_suppressed_vocal_rescues(
                            primary_lines, rescues
                        )
                        solo_rescue_cnt = len(rescues)

        if count_line_and_word_overlaps(primary_lines) > 0:
            raise DeepcutsError(f"Phrase repair produced overlaps on {song.name!r}")

        cache_payload = {
            "schema_version": 1,
            "model_id": acfg.cohere_model_id,
            "pcm_16k_sha256": psha,
            "full_song": full_doc,
            "windows": list(win_cache_by_bind.values()),
        }
        serialized_cache = json.dumps(cache_payload, indent=2, ensure_ascii=False) + "\n"
        if (not cache_path.exists()) or (
            cache_path.read_text(encoding="utf-8") != serialized_cache
        ):
            cache_path.write_text(serialized_cache, encoding="utf-8")

        n_sup = len(bundle.p1b_result.supported_switched_indices)
        n_brg = len(bundle.p1b_result.bridge_switched_indices)
        n_dis = len(bundle.disagreement_flagged_indices)
        n_rel = len(bundle.release_candidates)
        solo_note = f", {solo_rescue_cnt} ungated_solo" if solo_rescue_cnt else ""
        note = (
            f" + phrase_repair[{acfg.phrase_repair_mode}]: "
            f"{n_sup} sup, {n_brg} brg, {len(bundle.selected_window_ids)}/{bundle.total_candidate_windows} wins, "
            f"{n_dis} >500ms review, {n_rel} rel+{solo_note}"
        )
        repaired_aln = aln.model_copy(
            update={
                "lines": primary_lines,
                "aligner": f"{aln.aligner}+cohere_phrase_repair_{acfg.phrase_repair_mode}",
            }
        )
        return (repaired_aln, note)

    def _apply_optional_dual_lane_alignment(
        self,
        song: SongDir,
        stems: StemSet,
        aln: Alignment,
    ) -> tuple[Alignment, str]:
        """Run Phase 5.8 Dual-Lane Stem-Separated Refinement (`lead.wav` + `backing.wav`)."""
        from deepcuts.acoustic_signals import extract_label_free_acoustic_profile
        from deepcuts.dual_lane import apply_dual_lane_stem_alignment
        from deepcuts.errors import DeepcutsError
        from deepcuts.evals import _is_lead_globally_gutted
        from deepcuts.stages.align.islands import extract_vocal_features

        if not (stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists()):
            return (aln, "")

        lf = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
        bf = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
        if _is_lead_globally_gutted(lf.levels_db, bf.levels_db):
            return (aln, " + dual_lane[abstain:gutted_lead]")

        lead_prof = extract_label_free_acoustic_profile(
            song.root, stem_name="lead.wav", use_f0=self.cfg.align.use_f0
        )
        back_prof = extract_label_free_acoustic_profile(
            song.root, stem_name="backing.wav", use_f0=False, use_ctc_posteriors=True
        )
        dl_res = apply_dual_lane_stem_alignment(
            aln.lines,
            lead_prof,
            back_prof,
            is_lead_gutted=False,
        )
        if dl_res.lead_lane_overlaps > 0 or dl_res.backing_lane_overlaps > 0:
            raise DeepcutsError(
                f"Dual-lane alignment produced intra-lane overlaps on {song.name!r}: "
                f"lead={dl_res.lead_lane_overlaps}, backing={dl_res.backing_lane_overlaps}"
            )
        if not dl_res.realigned_backing_lines and not dl_res.extended_lead_hold_lines:
            return (aln, "")

        note = (
            f" + dual_lane[back:{len(dl_res.realigned_backing_lines)}, "
            f"lead_hold:{len(dl_res.extended_lead_hold_lines)}]"
        )
        updated = aln.model_copy(
            update={
                "lines": dl_res.lines,
                "aligner": f"{aln.aligner}+dual_lane_v1",
            }
        )
        return (updated, note)

    @staticmethod
    def _load_verified_oneshot_snapshot_arms(
        song_root: Path,
        expected_lines: list[Line],
        *,
        lead_override: Path | None = None,
        backing_override: Path | None = None,
    ) -> tuple[list[Line] | None, list[Line] | None, bool]:
        """Load `cold_lines` and `anchored_lines` from `alignment.oneshot_snapshot.json` only if stem SHAs & tokens match."""
        import json
        import unicodedata

        from deepcuts.acoustic_signals import compute_song_stem_sha256s
        from deepcuts.models import Line

        def _unicode_token_key(txt: str) -> str:
            norm = unicodedata.normalize("NFKC", txt or "")
            return "".join(
                ch.lower()
                for ch in norm
                if ch.isalnum() or unicodedata.category(ch)[0] in ("L", "M", "N")
            )

        snap_p = song_root / "alignment.oneshot_snapshot.json"
        if not snap_p.exists():
            return (None, None, False)
        try:
            sdoc = json.loads(snap_p.read_text("utf-8"))
            if not isinstance(sdoc, dict):
                return (None, None, False)
            snap_shas = sdoc.get("stem_sha256s")
            if not isinstance(snap_shas, dict) or not snap_shas:
                return (None, None, False)
            vocals_p = song_root / "stems" / "vocals.wav"
            if not vocals_p.is_file():
                return (None, None, False)
            cur_shas = compute_song_stem_sha256s(
                song_root,
                lead_wav_override=lead_override,
                backing_wav_override=backing_override,
            )
            if (
                not cur_shas
                or "vocals.wav" not in cur_shas
                or str(cur_shas["vocals.wav"]) in ("", "absent")
                or str(snap_shas.get("vocals.wav") or "") in ("", "absent")
                or set(snap_shas.keys()) != set(cur_shas.keys())
            ):
                return (None, None, False)
            for k_st, v_sha in cur_shas.items():
                rec_sha = snap_shas.get(k_st)
                if (
                    not isinstance(rec_sha, str)
                    or not rec_sha
                    or rec_sha == "absent"
                    or rec_sha != str(v_sha)
                ):
                    return (None, None, False)
            exp_sig = [[_unicode_token_key(w.text) for w in ln.words] for ln in expected_lines]
            raw_cold = sdoc.get("cold_lines")
            if not raw_cold:
                return (None, None, False)
            cold_lns = [Line.model_validate(x) for x in raw_cold]
            if [[_unicode_token_key(w.text) for w in ln.words] for ln in cold_lns] != exp_sig:
                return (None, None, False)
            has_mach_anc = bool(sdoc.get("has_machine_anchors", False))
            anc_lns: list[Line] | None = None
            if has_mach_anc and sdoc.get("anchored_lines"):
                cand_anc = [Line.model_validate(x) for x in sdoc["anchored_lines"]]
                if [[_unicode_token_key(w.text) for w in ln.words] for ln in cand_anc] == exp_sig:
                    anc_lns = cand_anc
                else:
                    has_mach_anc = False
            elif has_mach_anc:
                has_mach_anc = False
            return (cold_lns, anc_lns, has_mach_anc)
        except Exception:
            return (None, None, False)

    def _apply_canonical_phase59_recipe(
        self,
        song: SongDir,
        stems: StemSet,
        aln: Alignment,
        *,
        prof: object | None = None,
        precomputed_full_doc: dict[str, object] | None = None,
        allow_offline_fallback: bool = False,
    ) -> tuple[Alignment, str]:
        """Execute `run_canonical_phase59_post_selector_recipe` (`selective_p2 -> dual_lane -> 5.9A -> 5.9D -> 5.9B/C`)."""
        import json

        from deepcuts.acoustic_signals import (
            extract_label_free_acoustic_profile,
            resolve_alignment_vocal_pcm_16k,
        )
        from deepcuts.errors import DeepcutsError
        from deepcuts.phrase_repair import (
            build_label_free_disputed_island_windows,
            compute_cohere_cache_binding_key,
            dict_lines_to_models,
            run_canonical_phase59_post_selector_recipe,
            verify_cohere_cache_entry,
        )

        acfg = self.cfg.align
        samps, sr, wbytes, psha, _rkind = resolve_alignment_vocal_pcm_16k(
            song.root, stem_name=aln.stem
        )
        if prof is None:
            prof = extract_label_free_acoustic_profile(
                song.root, stem_name=aln.stem, use_f0=acfg.use_f0, use_ctc_posteriors=True
            )
        if prof is None:
            raise DeepcutsError(
                f"Could not extract acoustic profile for canonical Phase 5.9 recipe on {song.name!r}"
            )

        lines_toks = [[w.text for w in ln.words] for ln in aln.lines]
        full_bind_sha = compute_cohere_cache_binding_key(
            pcm_16k_sha256=psha,
            lines_or_tokens=lines_toks,
            model_id=acfg.cohere_model_id,
        )
        runner = self.cohere_runner
        cache_path = song.root / "cohere_nano_cache.json"
        cached_doc: dict[str, object] | None = None
        if precomputed_full_doc is not None:
            ok_pre, _ = verify_cohere_cache_entry(
                precomputed_full_doc,
                expected_pcm_16k_sha256=psha,
                expected_lines_or_tokens=aln.lines,
                expected_model_id=acfg.cohere_model_id,
            )
            if ok_pre:
                existing_wins: list[object] = []
                if cache_path.exists() and (not self.forced("align") or runner is None):
                    try:
                        raw_existing = json.loads(cache_path.read_text(encoding="utf-8"))
                        if isinstance(raw_existing, dict) and isinstance(
                            raw_existing.get("windows"), list
                        ):
                            existing_wins = raw_existing["windows"]
                    except Exception:
                        existing_wins = []
                cached_doc = {"full_song": precomputed_full_doc, "windows": existing_wins}
        if (
            cached_doc is None
            and cache_path.exists()
            and (not self.forced("align") or runner is None)
        ):
            try:
                raw_c = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw_c, dict) and isinstance(raw_c.get("full_song"), dict):
                    ok_c, _why = verify_cohere_cache_entry(
                        raw_c["full_song"],  # type: ignore[arg-type]
                        expected_pcm_16k_sha256=psha,
                        expected_lines_or_tokens=aln.lines,
                        expected_model_id=acfg.cohere_model_id,
                    )
                    if ok_c:
                        cached_doc = raw_c
            except Exception:
                cached_doc = None

        full_doc: dict[str, object]
        win_cache_by_bind: dict[str, dict[str, object]] = {}
        if cached_doc is not None:
            full_doc = cached_doc["full_song"]  # type: ignore[assignment]
            raw_wc = cached_doc.get("windows")
            if isinstance(raw_wc, list):
                for w_entry in raw_wc:
                    if isinstance(w_entry, dict) and isinstance(
                        w_entry.get("cache_binding_sha256"), str
                    ):
                        b_k = str(w_entry["cache_binding_sha256"])
                        if b_k in win_cache_by_bind and isinstance(
                            w_entry.get("lines_tokens"), list
                        ):
                            ok_dup, _ = verify_cohere_cache_entry(
                                w_entry,
                                expected_pcm_16k_sha256=psha,
                                expected_lines_or_tokens=w_entry["lines_tokens"],  # type: ignore[arg-type]
                                expected_model_id=acfg.cohere_model_id,
                                expected_window_start_s=float(w_entry.get("window_start_s", 0.0)),  # type: ignore[arg-type]
                                expected_window_end_s=(
                                    float(w_entry["window_end_s"])  # type: ignore[arg-type]
                                    if w_entry.get("window_end_s") is not None
                                    else None
                                ),
                            )
                            if not ok_dup:
                                continue
                        win_cache_by_bind[b_k] = w_entry
        else:
            if runner is None:
                if allow_offline_fallback:
                    raise _DefaultPostRecipeUnavailable()
                raise DeepcutsError(
                    f"No SHA-verified cohere_nano_cache.json for {song.name!r} and no active cohere_runner configured"
                )
            with self._step(
                f"Running Cohere Nano full-song forced + free-ASR pass ({acfg.cohere_model_id})"
            ):
                full_rows = runner.run_full_songs(  # type: ignore[attr-defined]
                    [
                        {
                            "song_key": song.name,
                            "dataset": "production",
                            "pcm_16k_sha256": psha,
                            "model_id": acfg.cohere_model_id,
                            "cache_binding_sha256": full_bind_sha,
                            "wav_16k_mono_bytes": wbytes,
                            "lines_tokens": lines_toks,
                        }
                    ]
                )
            full_doc = dict(full_rows[0])
            full_doc.pop("wav_16k_mono_bytes", None)
            full_doc["pcm_16k_sha256"] = psha
            full_doc["model_id"] = acfg.cohere_model_id
            full_doc["cache_binding_sha256"] = full_bind_sha

        full_nano_lines = dict_lines_to_models(
            full_doc["cohere_boundary_10ms"]["lines"],  # type: ignore[index]
            "cohere_boundary_10ms",
        )
        asr_doc: dict[str, object] = full_doc["cohere_verbatim_asr_10ms"]  # type: ignore[assignment]
        cand_wins = build_label_free_disputed_island_windows(
            song.name,
            aln.lines,
            full_nano_lines,
            asr_doc,
            prof,
            samps,
            sr,
            psha,
            model_id=acfg.cohere_model_id,
        )

        def _spec_binding_key(w_spec: dict[str, object]) -> str:
            raw_b = w_spec.get("cache_binding_sha256")
            if isinstance(raw_b, str) and raw_b:
                return raw_b
            return compute_cohere_cache_binding_key(
                pcm_16k_sha256=psha,
                lines_or_tokens=w_spec["lines_tokens"],  # type: ignore[arg-type]
                model_id=acfg.cohere_model_id,
                window_start_s=float(w_spec["window_start_s"]),  # type: ignore[arg-type]
                window_end_s=float(w_spec["window_end_s"]),  # type: ignore[arg-type]
            )

        def _lookup_verified_cached_window(
            w_spec: dict[str, object],
        ) -> dict[str, object] | None:
            b_key = _spec_binding_key(w_spec)
            c_hit = win_cache_by_bind.get(b_key)
            if c_hit is None:
                return None
            ok_w, _ = verify_cohere_cache_entry(
                c_hit,
                expected_pcm_16k_sha256=psha,
                expected_lines_or_tokens=w_spec["lines_tokens"],  # type: ignore[arg-type]
                expected_model_id=acfg.cohere_model_id,
                expected_window_start_s=float(w_spec["window_start_s"]),  # type: ignore[arg-type]
                expected_window_end_s=float(w_spec["window_end_s"]),  # type: ignore[arg-type]
            )
            return c_hit if ok_w else None

        def _verified_cached_windows_for_specs(
            specs: list[dict[str, object]],
        ) -> list[dict[str, object]]:
            out_verified: list[dict[str, object]] = []
            seen_binds: set[str] = set()
            for w_spec in specs:
                b_key = _spec_binding_key(w_spec)
                if b_key in seen_binds:
                    continue
                c_hit = _lookup_verified_cached_window(w_spec)
                if c_hit is not None:
                    seen_binds.add(b_key)
                    out_verified.append(c_hit)
            return out_verified

        def _run_needed_windows(needed: list[dict[str, object]]) -> list[dict[str, object]]:
            hits_by_bind: dict[str, dict[str, object]] = {}
            missing_w: list[dict[str, object]] = []
            seen_missing: set[str] = set()
            for w_spec in needed:
                b_key = _spec_binding_key(w_spec)
                c_hit = _lookup_verified_cached_window(w_spec)
                if c_hit is not None:
                    hits_by_bind[b_key] = c_hit
                elif b_key not in seen_missing:
                    seen_missing.add(b_key)
                    missing_w.append(w_spec)
            if missing_w:
                if runner is None:
                    if allow_offline_fallback:
                        raise _DefaultPostRecipeUnavailable()
                    raise DeepcutsError(
                        f"Missing {len(missing_w)} selective Cohere window(s) in cache for {song.name!r} and no cohere_runner configured"
                    )
                with self._step(f"Running selective Cohere Nano on {len(missing_w)} window(s)"):
                    fresh_w = runner.run_forced_windows(missing_w)  # type: ignore[attr-defined]
                for w_spec, w_res in zip(missing_w, fresh_w, strict=True):
                    b_key = _spec_binding_key(w_spec)
                    enriched = dict(w_res)
                    enriched.pop("wav_16k_mono_bytes", None)
                    enriched["pcm_16k_sha256"] = psha
                    enriched["model_id"] = acfg.cohere_model_id
                    enriched["cache_binding_sha256"] = b_key
                    hits_by_bind[b_key] = enriched
                    win_cache_by_bind[b_key] = enriched
            out_w: list[dict[str, object]] = []
            emitted: set[str] = set()
            for w_spec in needed:
                b_key = _spec_binding_key(w_spec)
                if b_key not in emitted and b_key in hits_by_bind:
                    emitted.add(b_key)
                    out_w.append(hits_by_bind[b_key])
            return out_w

        def _budget_verified_windows(
            budget_ids: set[str], *, execute_missing: bool = False
        ) -> list[dict[str, object]]:
            sel_specs = [w for w in cand_wins if str(w.get("window_id", "")) in budget_ids]
            if not sel_specs:
                return []
            if execute_missing:
                return _run_needed_windows(sel_specs)
            return _verified_cached_windows_for_specs(sel_specs)

        eff_p105 = _effective_use_phase105(acfg)
        eff_p113 = bool(acfg.use_phase113_symmetric_backbone)
        full_621 = bool(acfg.use_phase621_production_recipe or eff_p105 or eff_p113)
        full_59 = bool(acfg.use_phase59_recipe or full_621)
        res = run_canonical_phase59_post_selector_recipe(
            aln.lines,
            full_nano_lines,
            asr_doc,
            prof,
            song_dir_root=song.root,
            candidate_windows=cand_wins,
            window_runner=_run_needed_windows,
            lead_wav_override=stems.lead,
            backing_wav_override=stems.backing,
            enable_dual_lane=bool(full_59 or acfg.use_dual_lane_alignment),
            enable_all_line_releases=bool(full_59 or acfg.use_all_line_sustained_release_repair),
            enable_ungated_solo_rescue=bool(full_59 or acfg.use_ungated_solo_rescue),
            enable_opening_and_phrase_queue=bool(full_59 or acfg.use_phase59_opening_repair),
            phase59_phrase_mode="review_only",
            enrich_alt_interior_holds=bool(acfg.enrich_alt_interior_holds),
            disagreement_review_ms=acfg.phrase_repair_disagreement_review_ms,
        )

        p621_res = None
        eff_62a = bool(full_621 or acfg.use_phase621a_intraphrase_onsets)
        eff_622 = bool(acfg.use_phase622_early_onset_and_seam_fusion)
        eff_62b = bool(acfg.use_phase621b_sustained_releases)
        eff_62c = bool(full_621 or acfg.use_phase621c_intraphrase_alt_queue)
        if eff_62a or eff_622 or eff_62b or eff_62c:
            from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion

            p621_res = run_phase62_intraphrase_fusion(
                res.lines,
                full_nano_lines,
                asr_doc,
                _verified_cached_windows_for_specs(cand_wins),
                prof,
                candidate_windows=cand_wins,
                window_runner=_run_needed_windows,
                enable_62a_onsets=eff_62a,
                enable_622_early_seams=eff_622,
                enable_62b_releases=eff_62b,
                enable_62c_review_queue=eff_62c,
            )

        cache_payload = {
            "schema_version": 1,
            "model_id": acfg.cohere_model_id,
            "pcm_16k_sha256": psha,
            "full_song": full_doc,
            "windows": list(win_cache_by_bind.values()),
        }
        serialized_cache = json.dumps(cache_payload, indent=2, ensure_ascii=False) + "\n"
        if (not cache_path.exists()) or (
            cache_path.read_text(encoding="utf-8") != serialized_cache
        ):
            cache_path.write_text(serialized_cache, encoding="utf-8")

        dl_tag = (
            "+dual_lane_v1"
            if (res.dual_lane_realigned_backing_lines or res.dual_lane_extended_lead_hold_lines)
            else ""
        )
        p621_tag = ""
        final_lines = res.lines
        if p621_res is not None:
            final_lines = p621_res.lines
            parts_621 = []
            if eff_62a:
                parts_621.append("a")
            if eff_62b:
                parts_621.append("b")
            if eff_62c:
                parts_621.append("c")
            p621_tag = f"+phase621_{''.join(parts_621)}"

        lines_621a_saved = list(final_lines)
        p72_tag = ""
        p72_res = None
        eff_72a = bool(
            acfg.use_phase72a_guarded_phrase_alts
            or acfg.use_phase94_seam_selector
            or acfg.use_phase95_endpoint_chooser
            or acfg.use_phase96_acoustic_stem_chooser
            or acfg.use_phase97_joint_span_seam_viterbi
            or acfg.use_phase98_clean_evidence_viterbi
            or acfg.use_phase99_connected_phrase_optimizer
            or acfg.use_phase101_mbr_lattice
            or acfg.use_phase103_dedup_max_marginal
            or acfg.use_phase104_lineage_coherence
            or eff_p105
            or eff_p113
        )
        eff_72b = bool(
            acfg.use_phase72b_raw_vocal_choir_rescue
            or acfg.use_phase94_seam_selector
            or acfg.use_phase95_endpoint_chooser
            or acfg.use_phase96_acoustic_stem_chooser
            or acfg.use_phase97_joint_span_seam_viterbi
            or acfg.use_phase98_clean_evidence_viterbi
            or acfg.use_phase99_connected_phrase_optimizer
            or acfg.use_phase101_mbr_lattice
            or acfg.use_phase103_dedup_max_marginal
            or acfg.use_phase104_lineage_coherence
            or eff_p105
            or eff_p113
        )
        if eff_72a or eff_72b:
            from deepcuts.evals import _is_lead_globally_gutted
            from deepcuts.phase72_rescue import run_phase72_post_fusion_rescue
            from deepcuts.phrase_repair import extract_ungated_vocals_profile
            from deepcuts.stages.align import find_pure_backing_choir_spans
            from deepcuts.stages.align.islands import extract_vocal_features

            lf_lvl: list[float] = []
            lf_fs = 0.05
            c_spans: list[tuple[float, float]] = []
            u_prof = None
            b_ctc = None
            if (
                eff_72b
                and stems.lead
                and stems.lead.exists()
                and stems.backing
                and stems.backing.exists()
            ):
                lf_f = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                bf_f = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                lf_lvl, lf_fs = lf_f.levels_db, lf_f.frame_s
                if not _is_lead_globally_gutted(lf_f.levels_db, bf_f.levels_db):
                    c_spans = find_pure_backing_choir_spans(
                        lf_f.levels_db, bf_f.levels_db, lf_f.frame_s
                    )
                    if c_spans:
                        u_prof = extract_ungated_vocals_profile(song.root, use_f0=acfg.use_f0)
                        b_ctc = extract_label_free_acoustic_profile(
                            song.root,
                            stem_name="backing.wav",
                            use_f0=False,
                            use_ctc_posteriors=True,
                        )
            p72_res = run_phase72_post_fusion_rescue(
                final_lines,
                full_nano_lines=full_nano_lines,
                routed_profile=prof,
                asr_doc=asr_doc,
                ungated_vocals_profile=u_prof,
                backing_ctc_profile=b_ctc,
                lead_levels_db=lf_lvl,
                lead_frame_s=lf_fs,
                choir_spans=c_spans,
                enable_72a_phrase_promotion=eff_72a,
                enable_72b_choir_raw_vocal_rescue=eff_72b,
            )
            final_lines = p72_res.lines
            parts_72 = []
            if eff_72a:
                parts_72.append("a")
            if eff_72b:
                parts_72.append("b")
            p72_tag = f"+phase72_{''.join(parts_72)}"

        if (
            bool(acfg.use_phase92_learned_refiner)
            or bool(acfg.use_phase93_sequence_selector)
            or bool(acfg.use_phase94_seam_selector)
        ) and (
            bool(acfg.use_phase82a_corroborated_seam_snap)
            or bool(acfg.use_phase82b_phoneme_melisma_releases)
            or bool(acfg.use_phase91_learned_refiner)
        ):
            from deepcuts.errors import DeepcutsError

            raise DeepcutsError(
                "Phase 9.2 / 9.3 / 9.4 replace Phase 8.2 / 9.1 directly on top of 7.2A+B; "
                "do not enable them alongside Phase 8.2 or 9.1 flags."
            )
        if bool(acfg.use_phase93_sequence_selector) and bool(acfg.use_phase94_seam_selector):
            from deepcuts.errors import DeepcutsError

            raise DeepcutsError(
                "Do not enable use_phase93_sequence_selector and use_phase94_seam_selector together."
            )

        n_endpoint_flags = sum(
            int(bool(x))
            for x in (
                acfg.use_phase95_endpoint_chooser,
                acfg.use_phase96_acoustic_stem_chooser,
                acfg.use_phase97_joint_span_seam_viterbi,
                (
                    acfg.use_phase98_clean_evidence_viterbi
                    or acfg.use_phase99_connected_phrase_optimizer
                ),
                acfg.use_phase101_mbr_lattice,
                acfg.use_phase103_dedup_max_marginal,
                acfg.use_phase104_lineage_coherence,
                eff_p105,
                eff_p113,
            )
        )
        if n_endpoint_flags > 0 and (
            bool(acfg.use_phase91_learned_refiner)
            or bool(acfg.use_phase92_learned_refiner)
            or bool(acfg.use_phase93_sequence_selector)
            or bool(acfg.use_phase94_seam_selector)
        ):
            from deepcuts.errors import DeepcutsError

            raise DeepcutsError(
                "Do not enable Phase 9.5 / 9.6 / 9.7 / 9.8 / 9.9 / 10.1 / 10.3 / 10.4 / 10.5 / 11.3 endpoint choosers alongside Phase 9.1 / 9.2 / 9.3 / 9.4 flags."
            )
        if n_endpoint_flags > 1:
            from deepcuts.errors import DeepcutsError

            raise DeepcutsError(
                "Mutually exclusive alignment endpoint/lattice chooser flags enabled simultaneously: "
                "enable at most one of use_phase95_endpoint_chooser, use_phase96_acoustic_stem_chooser, "
                "use_phase97_joint_span_seam_viterbi, use_phase98_clean_evidence_viterbi/use_phase99_connected_phrase_optimizer, "
                "use_phase101_mbr_lattice, use_phase103_dedup_max_marginal, use_phase104_lineage_coherence, "
                "use_phase105_zero_encoder_damping, and use_phase113_symmetric_backbone."
            )

        lines_72ab_saved = list(final_lines)
        p82_tag = ""
        p82_res = None
        eff_82a = bool(
            acfg.use_phase82a_corroborated_seam_snap
            or acfg.use_phase95_endpoint_chooser
            or acfg.use_phase96_acoustic_stem_chooser
            or acfg.use_phase97_joint_span_seam_viterbi
            or acfg.use_phase98_clean_evidence_viterbi
            or acfg.use_phase99_connected_phrase_optimizer
            or acfg.use_phase101_mbr_lattice
            or acfg.use_phase103_dedup_max_marginal
            or acfg.use_phase104_lineage_coherence
            or eff_p105
            or eff_p113
        )
        eff_82b = bool(
            acfg.use_phase82b_phoneme_melisma_releases
            or acfg.use_phase95_endpoint_chooser
            or acfg.use_phase96_acoustic_stem_chooser
            or acfg.use_phase97_joint_span_seam_viterbi
            or acfg.use_phase98_clean_evidence_viterbi
            or acfg.use_phase99_connected_phrase_optimizer
            or acfg.use_phase101_mbr_lattice
            or acfg.use_phase103_dedup_max_marginal
            or acfg.use_phase104_lineage_coherence
            or eff_p105
            or eff_p113
        )
        if eff_82a or eff_82b:
            from deepcuts.phase82_micro_seams import run_phase82_micro_seam_refinement

            p82_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p82_sel_wins = _budget_verified_windows(p82_budget_ids)
            p82_res = run_phase82_micro_seam_refinement(
                final_lines,
                full_nano_lines,
                asr_doc,
                p82_sel_wins,
                prof,
                candidate_windows=cand_wins,
                enable_82a_seams=eff_82a,
                enable_82b_releases=eff_82b,
            )
            final_lines = p82_res.lines
            parts_82 = []
            if eff_82a:
                parts_82.append("a")
            if eff_82b:
                parts_82.append("b")
            p82_tag = f"+phase82_{''.join(parts_82)}"

        p91_tag = ""
        p91_res = None
        if bool(acfg.use_phase91_learned_refiner):
            from deepcuts.learned_refiner import (
                FrozenLearnedRefinerBundle,
                apply_learned_refiner_to_song,
            )

            repo_root = Path(__file__).resolve().parents[2]
            ref_path = Path(acfg.learned_refiner_model)
            if not ref_path.is_absolute():
                ref_path = repo_root / ref_path
            ref_bundle, _ = FrozenLearnedRefinerBundle.load(ref_path)
            p91_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p91_sel_wins = _budget_verified_windows(p91_budget_ids)
            p91_res = apply_learned_refiner_to_song(
                final_lines,
                full_nano_lines,
                asr_doc,
                p91_sel_wins,
                prof,
                ref_bundle,
                candidate_windows=cand_wins,
            )
            final_lines = p91_res.lines
            p91_tag = "+phase91_learned"

        p92_res = None
        if (
            bool(acfg.use_phase92_learned_refiner)
            or bool(acfg.use_phase93_sequence_selector)
            or bool(acfg.use_phase94_seam_selector)
        ):
            from deepcuts.learned_refiner import run_canonical_phase92_refinement
            from deepcuts.phase92_contract import load_phase92_bundle

            repo_root = Path(__file__).resolve().parents[2]
            ref92_path = Path(acfg.phase92_refiner_model)
            if not ref92_path.is_absolute():
                ref92_path = repo_root / ref92_path
            ref92_bundle, _, _ = load_phase92_bundle(ref92_path)
            p92_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p92_sel_wins = _budget_verified_windows(p92_budget_ids)
            p92_res = run_canonical_phase92_refinement(
                final_lines,
                full_nano_lines,
                asr_doc,
                p92_sel_wins,
                prof,
                ref92_bundle,
                candidate_windows=cand_wins,
            )
            final_lines = p92_res.lines
            p91_tag = "+phase92_full_edit_learned"

        p93_res = None
        if bool(acfg.use_phase93_sequence_selector):
            from deepcuts.phase93_contract import load_phase93_bundle
            from deepcuts.sequence_selector import run_canonical_phase93_sequence_selection

            repo_root = Path(__file__).resolve().parents[2]
            ref93_path = Path(acfg.phase93_selector_model)
            if not ref93_path.is_absolute():
                ref93_path = repo_root / ref93_path
            ref93_bundle, _, _ = load_phase93_bundle(ref93_path)
            p93_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p93_sel_wins = _budget_verified_windows(p93_budget_ids)
            p93_res = run_canonical_phase93_sequence_selection(
                final_lines,
                full_nano_lines,
                asr_doc,
                p93_sel_wins,
                prof,
                ref93_bundle,
                candidate_windows=cand_wins,
            )
            final_lines = p93_res.lines
            p91_tag = "+phase93a_nano_viterbi"

        p94_res = None
        if bool(acfg.use_phase94_seam_selector):
            from deepcuts.seam_sequence_selector import (
                FrozenSeamSequenceSelectorBundle,
                run_canonical_phase94_seam_sequence_selection,
            )

            repo_root = Path(__file__).resolve().parents[2]
            ref94_path = Path(acfg.phase94_selector_model)
            if not ref94_path.is_absolute():
                ref94_path = repo_root / ref94_path
            ref94_bundle, _ = FrozenSeamSequenceSelectorBundle.load(ref94_path)
            p94_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p94_sel_wins = _budget_verified_windows(p94_budget_ids)
            p94_res = run_canonical_phase94_seam_sequence_selection(
                final_lines,
                full_nano_lines,
                asr_doc,
                p94_sel_wins,
                prof,
                ref94_bundle,
                candidate_windows=cand_wins,
            )
            final_lines = p94_res.lines
            p91_tag = "+phase94_seam_viterbi"

        p95_res = None
        if bool(acfg.use_phase95_endpoint_chooser):
            from deepcuts.endpoint_chooser import (
                FrozenEndpointChooserBundle,
                run_canonical_phase95_endpoint_chooser,
            )
            from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion

            repo_root = Path(__file__).resolve().parents[2]
            ref95_path = Path(acfg.phase95_chooser_model)
            if not ref95_path.is_absolute():
                ref95_path = repo_root / ref95_path
            ref95_bundle, _ = FrozenEndpointChooserBundle.load(ref95_path)
            p95_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p95_sel_wins = _budget_verified_windows(p95_budget_ids)
            p95_622_lines = run_phase62_intraphrase_fusion(
                lines_621a_saved,
                full_nano_lines,
                asr_doc,
                p95_sel_wins,
                prof,
                candidate_windows=cand_wins,
                enable_62a_onsets=False,
                enable_622_early_seams=True,
                enable_62b_releases=False,
                enable_62c_review_queue=False,
            ).lines
            cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                song.root,
                final_lines,
                lead_override=stems.lead,
                backing_override=stems.backing,
            )
            p95_res = run_canonical_phase95_endpoint_chooser(
                final_lines,
                full_nano_lines,
                asr_doc,
                p95_sel_wins,
                prof,
                ref95_bundle,
                lines_621a=lines_621a_saved,
                lines_622=p95_622_lines,
                lines_72ab=lines_72ab_saved,
                cold_lines=cold_lns,
                anchored_lines=anc_lns,
                has_machine_anchors=has_mach_anc,
            )
            final_lines = p95_res.lines
            p91_tag = "+phase95_endpoint_chooser"

        p96_res = None
        if bool(acfg.use_phase96_acoustic_stem_chooser):
            from deepcuts.acoustic_stem_chooser import (
                FrozenAcousticStemChooserBundle,
                run_canonical_phase96_acoustic_stem_chooser,
            )
            from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion
            from deepcuts.stages.align.islands import extract_vocal_features

            repo_root = Path(__file__).resolve().parents[2]
            ref96_path = Path(acfg.phase96_chooser_model)
            if not ref96_path.is_absolute():
                ref96_path = repo_root / ref96_path
            ref96_bundle, _ = FrozenAcousticStemChooserBundle.load(ref96_path)
            p96_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p96_sel_wins = _budget_verified_windows(p96_budget_ids)
            p96_622_lines = run_phase62_intraphrase_fusion(
                lines_621a_saved,
                full_nano_lines,
                asr_doc,
                p96_sel_wins,
                prof,
                candidate_windows=cand_wins,
                enable_62a_onsets=False,
                enable_622_early_seams=True,
                enable_62b_releases=False,
                enable_62c_review_queue=False,
            ).lines
            cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                song.root,
                final_lines,
                lead_override=stems.lead,
                backing_override=stems.backing,
            )
            l_db = b_db = None
            s_fs = 0.05
            if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                lf_96 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                bf_96 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                l_db, b_db, s_fs = lf_96.levels_db, bf_96.levels_db, lf_96.frame_s
            p96_res = run_canonical_phase96_acoustic_stem_chooser(
                final_lines,
                full_nano_lines,
                asr_doc,
                p96_sel_wins,
                prof,
                ref96_bundle,
                lines_621a=lines_621a_saved,
                lines_622=p96_622_lines,
                lines_72ab=lines_72ab_saved,
                cold_lines=cold_lns,
                anchored_lines=anc_lns,
                has_machine_anchors=has_mach_anc,
                lead_levels_db=l_db,
                backing_levels_db=b_db,
                stem_frame_s=s_fs,
                song_dir_root=song.root,
            )
            final_lines = p96_res.lines
            p91_tag = "+phase96_acoustic_stem_chooser"

        p97_res = None
        if bool(acfg.use_phase97_joint_span_seam_viterbi):
            from deepcuts.acoustic_stem_chooser import FrozenAcousticStemChooserBundle
            from deepcuts.intra_phrase_fusion import run_phase62_intraphrase_fusion
            from deepcuts.joint_span_seam_viterbi import (
                FrozenJointSpanSeamBundle,
                run_canonical_phase97_joint_span_seam_viterbi,
            )
            from deepcuts.stages.align.islands import extract_vocal_features

            repo_root = Path(__file__).resolve().parents[2]
            ref96_path = Path(acfg.phase96_chooser_model)
            if not ref96_path.is_absolute():
                ref96_path = repo_root / ref96_path
            ref97_path = Path(acfg.phase97_viterbi_model)
            if not ref97_path.is_absolute():
                ref97_path = repo_root / ref97_path
            ref96_bundle, ref96_sha = FrozenAcousticStemChooserBundle.load(ref96_path)
            ref97_bundle, _ = FrozenJointSpanSeamBundle.load(
                ref97_path, expected_parent_phase96_sha256=ref96_sha
            )
            p97_budget_ids = (
                set(res.p57_bundle.selected_window_ids)
                | set(res.phase59_selected_window_ids)
                | set(p621_res.selected_window_ids if p621_res is not None else [])
            )
            p97_sel_wins = _budget_verified_windows(p97_budget_ids)
            p97_622_lines = run_phase62_intraphrase_fusion(
                lines_621a_saved,
                full_nano_lines,
                asr_doc,
                p97_sel_wins,
                prof,
                candidate_windows=cand_wins,
                enable_62a_onsets=False,
                enable_622_early_seams=True,
                enable_62b_releases=False,
                enable_62c_review_queue=False,
            ).lines
            cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                song.root,
                final_lines,
                lead_override=stems.lead,
                backing_override=stems.backing,
            )
            l_db = b_db = None
            s_fs = 0.05
            if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                lf_97 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                bf_97 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                l_db, b_db, s_fs = lf_97.levels_db, bf_97.levels_db, lf_97.frame_s
            p97_res = run_canonical_phase97_joint_span_seam_viterbi(
                final_lines,
                full_nano_lines,
                asr_doc,
                p97_sel_wins,
                prof,
                ref96_bundle,
                ref97_bundle,
                lines_621a=lines_621a_saved,
                lines_622=p97_622_lines,
                lines_72ab=lines_72ab_saved,
                cold_lines=cold_lns,
                anchored_lines=anc_lns,
                has_machine_anchors=has_mach_anc,
                lead_levels_db=l_db,
                backing_levels_db=b_db,
                stem_frame_s=s_fs,
                song_dir_root=song.root,
            )
            final_lines = p97_res.lines
            p91_tag = "+phase97_joint_span_seam_viterbi"

        p98_res = None
        p99_res = None
        p101_res = None
        p103_res = None
        p104_res = None
        p105_res = None
        p113_res = None
        if (
            bool(acfg.use_phase98_clean_evidence_viterbi)
            or bool(acfg.use_phase99_connected_phrase_optimizer)
            or bool(acfg.use_phase101_mbr_lattice)
            or bool(acfg.use_phase103_dedup_max_marginal)
            or bool(acfg.use_phase104_lineage_coherence)
            or eff_p105
            or eff_p113
        ):
            enabled_lattice_flags = [
                flag_name
                for flag_name, is_on in (
                    (
                        "use_phase98_clean_evidence_viterbi",
                        bool(acfg.use_phase98_clean_evidence_viterbi),
                    ),
                    (
                        "use_phase99_connected_phrase_optimizer",
                        bool(acfg.use_phase99_connected_phrase_optimizer),
                    ),
                    ("use_phase101_mbr_lattice", bool(acfg.use_phase101_mbr_lattice)),
                    ("use_phase103_dedup_max_marginal", bool(acfg.use_phase103_dedup_max_marginal)),
                    ("use_phase104_lineage_coherence", bool(acfg.use_phase104_lineage_coherence)),
                    (
                        "use_phase105_zero_encoder_damping",
                        eff_p105,
                    ),
                    (
                        "use_phase113_symmetric_backbone",
                        eff_p113,
                    ),
                )
                if is_on
            ]
            if len(enabled_lattice_flags) > 1 and set(enabled_lattice_flags) != {
                "use_phase98_clean_evidence_viterbi",
                "use_phase99_connected_phrase_optimizer",
            }:
                raise DeepcutsError(
                    "Mutually exclusive alignment lattice/phrase decoder flags enabled simultaneously: "
                    f"{', '.join(enabled_lattice_flags)}"
                )

            from deepcuts.intra_phrase_fusion import select_phase62_disagreement_windows
            from deepcuts.phrase_repair import select_phase59_disagreement_windows

            lines_pre_p98 = list(final_lines)
            cache_cnt_before_98_99 = len(win_cache_by_bind)
            p98_99_w59 = select_phase59_disagreement_windows(cand_wins, res.lines, full_nano_lines)
            p98_99_w62 = select_phase62_disagreement_windows(
                cand_wins, res.lines, full_nano_lines, profile=prof, asr_doc=asr_doc
            )
            p98_99_budget_id_set = (
                {str(x) for x in res.p57_bundle.selected_window_ids if str(x)}
                | {str(x) for x in res.phase59_selected_window_ids if str(x)}
                | {
                    str(x)
                    for x in (p621_res.selected_window_ids if p621_res is not None else [])
                    if str(x)
                }
            )
            direct_bind_keys = {_spec_binding_key(w) for w in (*p98_99_w59, *p98_99_w62)}
            p98_99_sel_specs = [
                w
                for w in cand_wins
                if _spec_binding_key(w) in direct_bind_keys
                or str(w.get("window_id", "")) in p98_99_budget_id_set
            ]
            p98_99_exec_wins = _run_needed_windows(p98_99_sel_specs) if p98_99_sel_specs else []
            if len(win_cache_by_bind) != cache_cnt_before_98_99:
                updated_cache_payload = {
                    "schema_version": 1,
                    "model_id": acfg.cohere_model_id,
                    "pcm_16k_sha256": psha,
                    "full_song": full_doc,
                    "windows": list(win_cache_by_bind.values()),
                }
                cache_path.write_text(
                    json.dumps(updated_cache_payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

            if bool(acfg.use_phase99_connected_phrase_optimizer):
                from deepcuts.clean_evidence_viterbi import FrozenCleanEvidenceViterbiBundle
                from deepcuts.connected_phrase_optimizer import (
                    FrozenConnectedPhraseBundle,
                    run_canonical_phase99_connected_phrase_optimizer,
                )
                from deepcuts.stages.align.islands import extract_vocal_features

                repo_root = Path(__file__).resolve().parents[2]
                ref98_path = Path(acfg.phase98_viterbi_model)
                if not ref98_path.is_absolute():
                    ref98_path = repo_root / ref98_path
                ref99_path = Path(acfg.phase99_phrase_model)
                if not ref99_path.is_absolute():
                    ref99_path = repo_root / ref99_path
                ref98_bundle, ref98_sha = FrozenCleanEvidenceViterbiBundle.load(ref98_path)
                ref99_bundle, _ = FrozenConnectedPhraseBundle.load(
                    ref99_path, expected_parent_phase98_sha256=ref98_sha
                )
                if (
                    not isinstance(ref99_bundle.parent_phase98_bundle_sha256, str)
                    or not ref99_bundle.parent_phase98_bundle_sha256.strip()
                    or ref99_bundle.parent_phase98_bundle_sha256 != ref98_sha
                ):
                    raise DeepcutsError(
                        f"Phase 9.9 bundle {ref99_path} missing or mismatched parent_phase98_bundle_sha256: "
                        f"expected {ref98_sha!r}, got {ref99_bundle.parent_phase98_bundle_sha256!r}"
                    )
                cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    lines_pre_p98,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )
                l_db = b_db = None
                s_fs = 0.05
                if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                    lf_99 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf_99 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    l_db, b_db, s_fs = lf_99.levels_db, bf_99.levels_db, lf_99.frame_s
                p99_res = run_canonical_phase99_connected_phrase_optimizer(
                    lines_pre_p98,
                    full_nano_lines,
                    asr_doc,
                    p98_99_exec_wins,
                    prof,
                    ref98_bundle,
                    ref99_bundle,
                    lines_621a=lines_621a_saved,
                    lines_72ab=lines_72ab_saved,
                    cold_lines=cold_lns,
                    anchored_lines=anc_lns,
                    has_machine_anchors=has_mach_anc,
                    lead_levels_db=l_db,
                    backing_levels_db=b_db,
                    stem_frame_s=s_fs,
                    song_dir_root=song.root,
                )
                final_lines = p99_res.lines
                p91_tag = "+phase99_connected_phrase_optimizer"
            elif bool(acfg.use_phase101_mbr_lattice):
                from deepcuts.phase101_mbr_lattice import (
                    FrozenPhase101MbrLatticeBundle,
                    run_canonical_phase101_mbr_lattice,
                )
                from deepcuts.stages.align.islands import extract_vocal_features

                repo_root = Path(__file__).resolve().parents[2]
                ref101_path = Path(acfg.phase101_mbr_lattice_model)
                if not ref101_path.is_absolute():
                    ref101_path = repo_root / ref101_path
                ref101_bundle, _ = FrozenPhase101MbrLatticeBundle.load(ref101_path)
                cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    lines_pre_p98,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )
                l_db = b_db = None
                s_fs = 0.05
                if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                    lf_101 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf_101 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    l_db, b_db, s_fs = lf_101.levels_db, bf_101.levels_db, lf_101.frame_s
                p101_res = run_canonical_phase101_mbr_lattice(
                    lines_pre_p98,
                    full_nano_lines,
                    asr_doc,
                    p98_99_exec_wins,
                    prof,
                    ref101_bundle,
                    lines_621a=lines_621a_saved,
                    lines_72ab=lines_72ab_saved,
                    cold_lines=cold_lns,
                    anchored_lines=anc_lns,
                    has_machine_anchors=has_mach_anc,
                    lead_levels_db=l_db,
                    backing_levels_db=b_db,
                    stem_frame_s=s_fs,
                    song_dir_root=song.root,
                )
                final_lines = p101_res.lines
                p91_tag = "+phase101_mbr_lattice"
            elif bool(acfg.use_phase103_dedup_max_marginal):
                from deepcuts.phase103_dedup_max_marginal import (
                    FrozenPhase103DedupMaxMarginalBundle,
                    run_canonical_phase103_dedup_max_marginal,
                )
                from deepcuts.stages.align.islands import extract_vocal_features

                repo_root = Path(__file__).resolve().parents[2]
                ref103_path = Path(acfg.phase103_dedup_max_marginal_model)
                if not ref103_path.is_absolute():
                    ref103_path = repo_root / ref103_path
                ref103_bundle, _ = FrozenPhase103DedupMaxMarginalBundle.load(ref103_path)
                cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    lines_pre_p98,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )
                l_db = b_db = None
                s_fs = 0.05
                if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                    lf_103 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf_103 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    l_db, b_db, s_fs = lf_103.levels_db, bf_103.levels_db, lf_103.frame_s
                p103_res = run_canonical_phase103_dedup_max_marginal(
                    lines_pre_p98,
                    full_nano_lines,
                    asr_doc,
                    p98_99_exec_wins,
                    prof,
                    ref103_bundle,
                    lines_621a=lines_621a_saved,
                    lines_72ab=lines_72ab_saved,
                    cold_lines=cold_lns,
                    anchored_lines=anc_lns,
                    has_machine_anchors=has_mach_anc,
                    lead_levels_db=l_db,
                    backing_levels_db=b_db,
                    stem_frame_s=s_fs,
                    song_dir_root=song.root,
                )
                final_lines = p103_res.lines
                p91_tag = "+phase103_dedup_max_marginal"
            elif bool(acfg.use_phase104_lineage_coherence):
                from deepcuts.phase104_anchorfree_lineage_coherence import (
                    FrozenPhase104LineageCoherenceBundle,
                    run_canonical_phase104_lineage_coherence,
                )
                from deepcuts.stages.align.islands import extract_vocal_features

                repo_root = Path(__file__).resolve().parents[2]
                ref104_path = Path(acfg.phase104_lineage_coherence_model)
                if not ref104_path.is_absolute():
                    ref104_path = repo_root / ref104_path
                ref104_bundle, _ = FrozenPhase104LineageCoherenceBundle.load(ref104_path)
                cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    lines_pre_p98,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )
                l_db = b_db = None
                s_fs = 0.05
                if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                    lf_104 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf_104 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    l_db, b_db, s_fs = lf_104.levels_db, bf_104.levels_db, lf_104.frame_s
                p104_res = run_canonical_phase104_lineage_coherence(
                    lines_pre_p98,
                    full_nano_lines,
                    asr_doc,
                    p98_99_exec_wins,
                    prof,
                    ref104_bundle,
                    lines_621a=lines_621a_saved,
                    lines_72ab=lines_72ab_saved,
                    cold_lines=cold_lns,
                    anchored_lines=anc_lns,
                    has_machine_anchors=has_mach_anc,
                    lead_levels_db=l_db,
                    backing_levels_db=b_db,
                    stem_frame_s=s_fs,
                    song_dir_root=song.root,
                )
                final_lines = p104_res.lines
                p91_tag = "+phase104_anchorfree_lineage_coherence"
            elif eff_p105:
                from deepcuts.phase105_zero_encoder_damping import (
                    FrozenPhase105ZeroEncoderDampingBundle,
                    run_canonical_phase105_zero_encoder_damping,
                )
                from deepcuts.stages.align.islands import extract_vocal_features

                repo_root = Path(__file__).resolve().parents[2]
                ref105_path = Path(acfg.phase105_zero_encoder_damping_model)
                if not ref105_path.is_absolute():
                    ref105_path = repo_root / ref105_path
                ref105_bundle, _ = FrozenPhase105ZeroEncoderDampingBundle.load(ref105_path)
                cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    lines_pre_p98,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )
                l_db = b_db = None
                s_fs = 0.05
                if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                    lf_105 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf_105 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    l_db, b_db, s_fs = lf_105.levels_db, bf_105.levels_db, lf_105.frame_s
                p105_res = run_canonical_phase105_zero_encoder_damping(
                    lines_pre_p98,
                    full_nano_lines,
                    asr_doc,
                    p98_99_exec_wins,
                    prof,
                    ref105_bundle,
                    lines_621a=lines_621a_saved,
                    lines_72ab=lines_72ab_saved,
                    cold_lines=cold_lns,
                    anchored_lines=anc_lns,
                    has_machine_anchors=has_mach_anc,
                    lead_levels_db=l_db,
                    backing_levels_db=b_db,
                    stem_frame_s=s_fs,
                    song_dir_root=song.root,
                )
                final_lines = p105_res.lines
                p91_tag = "+phase105_zero_encoder_damping"
            elif eff_p113:
                from deepcuts.phase105_zero_encoder_damping import (
                    FrozenPhase105ZeroEncoderDampingBundle,
                )
                from deepcuts.phase113_symmetric_backbone import (
                    FrozenPhase113SymmetricBackboneBundle,
                    run_canonical_phase113_symmetric_backbone,
                )
                from deepcuts.stages.align.islands import extract_vocal_features

                repo_root = Path(__file__).resolve().parents[2]
                ref105_path = Path(acfg.phase105_zero_encoder_damping_model)
                if not ref105_path.is_absolute():
                    ref105_path = repo_root / ref105_path
                ref105_bundle, _ = FrozenPhase105ZeroEncoderDampingBundle.load(ref105_path)
                ref113_path = Path(acfg.phase113_symmetric_backbone_model)
                if not ref113_path.is_absolute():
                    ref113_path = repo_root / ref113_path
                ref113_bundle, _ = FrozenPhase113SymmetricBackboneBundle.load(ref113_path)
                cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    lines_pre_p98,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )
                l_db = b_db = None
                s_fs = 0.05
                if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                    lf_113 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf_113 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    l_db, b_db, s_fs = lf_113.levels_db, bf_113.levels_db, lf_113.frame_s
                p113_res = run_canonical_phase113_symmetric_backbone(
                    lines_pre_p98,
                    full_nano_lines,
                    asr_doc,
                    p98_99_exec_wins,
                    prof,
                    ref105_bundle,
                    ref113_bundle,
                    lines_621a=lines_621a_saved,
                    lines_72ab=lines_72ab_saved,
                    cold_lines=cold_lns,
                    anchored_lines=anc_lns,
                    has_machine_anchors=has_mach_anc,
                    lead_levels_db=l_db,
                    backing_levels_db=b_db,
                    stem_frame_s=s_fs,
                    song_dir_root=song.root,
                )
                final_lines = p113_res.lines
                p91_tag = "+phase113_symmetric_backbone"
            else:
                from deepcuts.clean_evidence_viterbi import (
                    FrozenCleanEvidenceViterbiBundle,
                    run_canonical_phase98_clean_evidence_viterbi,
                )
                from deepcuts.stages.align.islands import extract_vocal_features

                repo_root = Path(__file__).resolve().parents[2]
                ref98_path = Path(acfg.phase98_viterbi_model)
                if not ref98_path.is_absolute():
                    ref98_path = repo_root / ref98_path
                ref98_bundle, _ = FrozenCleanEvidenceViterbiBundle.load(ref98_path)
                cold_lns, anc_lns, has_mach_anc = self._load_verified_oneshot_snapshot_arms(
                    song.root,
                    lines_pre_p98,
                    lead_override=stems.lead,
                    backing_override=stems.backing,
                )
                l_db = b_db = None
                s_fs = 0.05
                if stems.lead and stems.lead.exists() and stems.backing and stems.backing.exists():
                    lf_98 = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
                    bf_98 = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
                    l_db, b_db, s_fs = lf_98.levels_db, bf_98.levels_db, lf_98.frame_s
                p98_res = run_canonical_phase98_clean_evidence_viterbi(
                    lines_pre_p98,
                    full_nano_lines,
                    asr_doc,
                    p98_99_exec_wins,
                    prof,
                    ref98_bundle,
                    lines_621a=lines_621a_saved,
                    lines_72ab=lines_72ab_saved,
                    cold_lines=cold_lns,
                    anchored_lines=anc_lns,
                    has_machine_anchors=has_mach_anc,
                    lead_levels_db=l_db,
                    backing_levels_db=b_db,
                    stem_frame_s=s_fs,
                    song_dir_root=song.root,
                )
                final_lines = p98_res.lines
                p91_tag = "+phase98_clean_evidence_viterbi"

        vrec_res = None
        if (
            bool(acfg.reconcile_uncovered_lead_vocals)
            and stems.lead
            and stems.lead.exists()
            and stems.backing
            and stems.backing.exists()
        ):
            from deepcuts.stages.align.islands import extract_vocal_features
            from deepcuts.vocal_reconciler import reconcile_uncovered_foreground_lead_vocals

            lf_r = extract_vocal_features(stems.lead, use_vad=False, use_f0=False)
            bf_r = extract_vocal_features(stems.backing, use_vad=False, use_f0=False)
            vrec_res = reconcile_uncovered_foreground_lead_vocals(
                final_lines,
                prof,
                lead_levels_db=lf_r.levels_db,
                backing_levels_db=bf_r.levels_db,
                stem_frame_s=lf_r.frame_s,
                asr_doc=asr_doc,
            )
            if vrec_res.inserted_lines:
                final_lines = vrec_res.lines

        note = (
            f" + phase59_recipe[sel_p2+dl:{len(res.dual_lane_realigned_backing_lines)}/{len(res.dual_lane_extended_lead_hold_lines)}, "
            f"rel:{len(res.all_line_release_candidates)}, solo:{len(res.solo_rescues)}, "
            f"open:{len(res.opening_repaired_indices)}, alt:{len(res.queued_phrase_alt_indices)}]"
        )
        if p621_res is not None:
            note += (
                f" + phase621[on:{len(p621_res.onset_edits)}, "
                f"trim:{len(p621_res.trimmed_preceding_releases)}, "
                f"rel:{len(p621_res.release_extensions)}, "
                f"alt:{len(p621_res.queued_intraphrase_alt_indices)}]"
            )
        if p72_res is not None:
            note += (
                f" + phase72[prom:{len(p72_res.promoted_phrase_alts)}, "
                f"choir_raw:{len(p72_res.choir_suppressed_rescues)}]"
            )
        if p82_res is not None:
            note += (
                f" + phase82[seam:{len(p82_res.seam_and_entrance_edits)}, "
                f"rel:{len(p82_res.melisma_release_extensions)}]"
            )
        if p91_res is not None:
            note += (
                f" + phase91[on:{len(p91_res.applied_onset_edits)}, "
                f"rel:{len(p91_res.applied_release_edits)}]"
            )
        if p92_res is not None:
            note += (
                f" + phase92[on:{len(p92_res.applied_onset_edits)}, "
                f"rel:{len(p92_res.applied_release_edits)}, "
                f"sust82b:{p92_res.sustained_release_extensions_count}]"
            )
        if p93_res is not None:
            note += f" + phase93[edits:{len(p93_res.selected_word_edits)}]"
        if p94_res is not None:
            note += (
                f" + phase94[edits:{len(p94_res.selected_word_edits)}, "
                f"rel:{p94_res.sustained_release_extensions_count}]"
            )
        if p95_res is not None:
            note += (
                f" + phase95[words:{p95_res.changed_words_count}, "
                f"s:{p95_res.changed_starts_count}, e:{p95_res.changed_ends_count}]"
            )
        if p96_res is not None:
            note += (
                f" + phase96[words:{p96_res.changed_words_count}, "
                f"s:{p96_res.changed_starts_count}, e:{p96_res.changed_ends_count}]"
            )
        if p97_res is not None:
            note += (
                f" + phase97[words:{p97_res.changed_words_count}, "
                f"s:{p97_res.changed_starts_count}, e:{p97_res.changed_ends_count}]"
            )
        if p101_res is not None:
            note += (
                f" + phase101[words:{p101_res.changed_words_count}, "
                f"s:{p101_res.changed_starts_count}, e:{p101_res.changed_ends_count}]"
            )
        if p103_res is not None:
            note += (
                f" + phase103[words:{p103_res.changed_words_count}, "
                f"s:{p103_res.changed_starts_count}, e:{p103_res.changed_ends_count}]"
            )
        if p104_res is not None:
            note += (
                f" + phase104[words:{p104_res.changed_words_count}, "
                f"s:{p104_res.changed_starts_count}, e:{p104_res.changed_ends_count}]"
            )
        if p105_res is not None:
            note += (
                f" + phase105[words:{p105_res.changed_words_count}, "
                f"s:{p105_res.changed_starts_count}, e:{p105_res.changed_ends_count}]"
            )
        if p113_res is not None:
            note += (
                f" + phase113[words:{p113_res.changed_words_count}, "
                f"s:{p113_res.changed_starts_count}, e:{p113_res.changed_ends_count}, "
                f"pb:{p113_res.pillar_b_edits_count}]"
            )
        if vrec_res is not None and vrec_res.inserted_lines:
            note += f" + vocal_reconciled:{len(vrec_res.inserted_lines)}"

        uncovered_spans: list[tuple[float, float]] = list(aln.uncovered_vocal_spans or [])
        if stems.vocals.exists():
            from deepcuts.evals import find_uncovered_vocal_windows

            uncovered_wins = find_uncovered_vocal_windows(
                stems.vocals,
                final_lines,
                non_vocal_spans=aln.non_vocal_spans,
                lead_wav=stems.lead if (stems.lead and stems.lead.exists()) else None,
                backing_wav=stems.backing if (stems.backing and stems.backing.exists()) else None,
            )
            uncovered_spans = [(round(w[0], 2), round(w[1], 2)) for w in uncovered_wins]
            if uncovered_spans:
                note += f" + uncovered_vocals:{len(uncovered_spans)}"

        updated = aln.model_copy(
            update={
                "lines": final_lines,
                "uncovered_vocal_spans": uncovered_spans,
                "aligner": f"{aln.aligner}+cohere_phrase_repair_selective_p2{dl_tag}+phase59_review_v1{p621_tag}{p72_tag}{p82_tag}{p91_tag}",
            }
        )
        return (updated, note)

    def attribute_singers(
        self,
        song: SongDir,
        stems: StemSet | None = None,
        aln: Alignment | None = None,
    ) -> Path | None:
        """Write background UI-decoupled `singer_attribution.json` sidecar without mutating alignment."""
        scfg = self.cfg.singer_attribution
        if not scfg.enabled:
            return None
        try:
            from deepcuts.singer_attribution import (
                compute_singer_attribution_code_sha256,
                compute_song_singer_attribution,
                get_encoder_thresholds,
                load_artist_roster_and_anchors,
                load_existing_references,
                resolve_singer_backend,
            )

            stems = stems or (song.load_stems() if song.stems_path.exists() else None)
            aln = aln or (song.load_alignment() if song.alignment_path.exists() else None)
            if stems is None or aln is None or not stems.vocals.exists():
                return None

            meta = song.load_meta()
            repo_root = Path(__file__).resolve().parents[2]
            rosters_p = expand(scfg.rosters_path)
            if not rosters_p.is_absolute():
                rosters_p = repo_root / rosters_p
            roster, anchors_by_song = load_artist_roster_and_anchors(
                meta.artist, rosters_p if rosters_p.exists() else None
            )
            anchor_lines = anchors_by_song.get(song.name)
            sibling_anchor_lines = {
                s_name: amap for s_name, amap in anchors_by_song.items() if s_name != song.name
            }

            siblings_by_name: dict[str, tuple[str, Alignment, StemSet]] = {}
            # Always load confirmed anchor songs for this artist so per-song runs receive anchors
            if sibling_anchor_lines and self.cfg.library_path.exists():
                for anc_song_name in sibling_anchor_lines:
                    anc_dir = self.cfg.library_path / anc_song_name
                    anc_sd = SongDir(anc_dir)
                    if (
                        anc_sd.meta_path.exists()
                        and anc_sd.alignment_path.exists()
                        and anc_sd.stems_path.exists()
                    ):
                        try:
                            anc_stems = anc_sd.load_stems()
                            if anc_stems.vocals.exists():
                                siblings_by_name[anc_sd.name] = (
                                    anc_sd.name,
                                    anc_sd.load_alignment(),
                                    anc_stems,
                                )
                        except Exception:
                            continue

            if scfg.catalog_link and self.cfg.library_path.exists():
                artist_norm = meta.artist.strip().lower()
                for cand_dir in sorted(self.cfg.library_path.glob("*/")):
                    if len(siblings_by_name) >= scfg.max_catalog_siblings:
                        break
                    if cand_dir.resolve() == song.root.resolve():
                        continue
                    sib = SongDir(cand_dir)
                    if sib.name in siblings_by_name or not (
                        sib.meta_path.exists()
                        and sib.alignment_path.exists()
                        and sib.stems_path.exists()
                    ):
                        continue
                    try:
                        sib_meta = sib.load_meta()
                        if sib_meta.artist.strip().lower() != artist_norm:
                            continue
                        sib_stems = sib.load_stems()
                        if not sib_stems.vocals.exists():
                            continue
                        siblings_by_name[sib.name] = (sib.name, sib.load_alignment(), sib_stems)
                    except Exception:
                        continue

            siblings = list(siblings_by_name.values())
            backend = resolve_singer_backend(scfg.backend, scfg.allow_noncommercial)
            tspec = get_encoder_thresholds(backend)
            voice_weights = None
            if backend.partition(":")[0] == "voice_id_v1":
                from deepcuts.voice_sidecar import installed_fingerprint

                voice_weights = installed_fingerprint(backend)

            fp_inputs: list[Path | None] = [
                stems.vocals,
                stems.lead,
                stems.backing,
                song.alignment_path,
                rosters_p if rosters_p.exists() else None,
            ]
            params = {
                "cfg": scfg.model_dump(mode="json"),
                "thresholds": tspec.model_dump(mode="json"),
                "backend": backend,
                "voice_weights": voice_weights,
                "code_sha256": compute_singer_attribution_code_sha256(),
                "siblings": [s[0] for s in siblings],
            }
            fp = fingerprint(fp_inputs, params)
            if (
                not self.forced("singers")
                and song.is_fresh("singers", fp)
                and song.singer_attribution_path.exists()
            ):
                self._done("singers", "sidecar", cached=True)
                return song.singer_attribution_path

            existing_refs = load_existing_references(song.singer_attribution_path)
            with self._step("Attributing singers (background sidecar)"):
                attr = compute_song_singer_attribution(
                    song_name=song.name,
                    meta=meta,
                    alignment=aln.model_copy(deep=True),
                    stems=stems,
                    backend_id=backend,
                    allow_noncommercial=scfg.allow_noncommercial,
                    sibling_songs=siblings,
                    roster=roster or None,
                    anchor_lines=anchor_lines,
                    sibling_anchor_lines=sibling_anchor_lines or None,
                    existing_references=existing_refs,
                    stickiness=scfg.stickiness,
                )
            song.save_singer_attribution(attr)
            song.mark("singers", fp)
            mode_lbl = (
                f"{attr.diagnosis.estimated_singer_count} voices"
                if attr.diagnosis.is_likely_multi_singer
                else "solo voice"
            )
            self._done(
                "singers",
                f"{mode_lbl}, sep={attr.diagnosis.vocal_tract_separation:.2f} -> {song.singer_attribution_path.name}",
            )
            return song.singer_attribution_path
        except Exception as exc:
            if not scfg.non_blocking:
                raise
            self.console.print(f"[yellow]![/] singers   background sidecar skipped: {exc}")
            return None

    def diarize(self, song: SongDir, stems: StemSet) -> None:
        if not self.cfg.diarize.enabled:
            return
        from deepcuts.stages.diarize import run_diarization, save_turns

        fp = fingerprint([stems.vocals], self.cfg.diarize.model_dump(mode="json"))
        if (
            not self.forced("diarize")
            and song.is_fresh("diarize", fp)
            and song.diarization_path.exists()
        ):
            self._done("diarize", "", cached=True)
            return
        with self._step("Diarizing singers"):
            turns = run_diarization(
                stems.vocals, self.cfg.diarize, resolve_device(self.cfg.align.device)
            )
        save_turns(song.diarization_path, turns)
        song.mark("diarize", fp)
        self._done("diarize", f"{len({t[2] for t in turns})} voices, {len(turns)} turns")

    def set_media(self, song: SongDir, media: dict[str, Path | None]) -> None:
        from deepcuts.stages.media import clear_media, import_media

        for slot, src in media.items():
            if src is not None:
                dst = import_media(song, slot, src)
                self.console.print(f"[green]✓[/] {slot:<9} {dst.name} (saved in the song folder)")
            elif clear_media(song, slot):
                self.console.print(f"[dim]·[/] {slot:<9} removed the song's own {slot} file")

    def render(self, song: SongDir, stems: StemSet | None = None) -> dict[str, Path]:
        import shutil

        from deepcuts.evals import check_stem_leakage
        from deepcuts.stages.media import background_file, ensure_cover
        from deepcuts.stages.render import output_paths, run_render

        stems = stems or song.load_stems()
        if (
            self.cfg.separation.backing == "keep"
            and self.cfg.separation.auto_remove_leaking_backing
            and stems.lead is not None
            and stems.backing is not None
            and song.alignment_path.exists()
        ):
            leaks = check_stem_leakage(stems, song.load_alignment().lines)
            if leaks:
                self.console.print(
                    f"[yellow]![/] stems     lead vocals routed to backing on {len(leaks)} "
                    "line(s); using clean instrumental.wav"
                )
                shutil.copy2(stems.instrumental, stems.karaoke)
        rc = self.cfg.render
        cover = (
            ensure_cover(song)
            if rc.video and (rc.cover_intro or rc.background == "cover")
            else None
        )
        inputs = [
            song.alignment_path,
            song.overrides_path,
            song.diarization_path,
            stems.karaoke,
            cover,
            background_file(song) if rc.video else None,
        ]
        if self.cfg.render.guide_vocals > 0:
            inputs.append(stems.vocals)
        params = {
            "render": self.cfg.render.model_dump(mode="json"),
            "diarize": self.cfg.diarize.enabled,
        }
        fp = fingerprint(inputs, params)
        expected = output_paths(song)
        if not self.cfg.render.video:
            expected.pop("video")
        if (
            not self.forced("render")
            and song.is_fresh("render", fp)
            and all(p.exists() for p in expected.values())
        ):
            self._done("render", str(expected.get("video", expected["ass"]).name), cached=True)
            return expected
        if self.cfg.render.video:
            require("ffmpeg")
        with self._step(
            "Rendering karaoke video" if self.cfg.render.video else "Writing subtitles"
        ):
            outputs = run_render(song, stems, self.cfg)
        song.mark("render", fp)
        self._done("render", str(outputs.get("video", outputs["ass"]).name))
        return outputs

    # ---- everything --------------------------------------------------------------------
    def make(
        self,
        source: str,
        artist: str | None = None,
        title: str | None = None,
        album: str | None = None,
        lyrics_file: Path | None = None,
        media: dict[str, Path | None] | None = None,
    ) -> MakeResult:
        """`media`: {"cover"|"background": file to import, or None to clear that slot}."""
        song = self.ingest(source, artist, title, album)
        self.set_media(song, media or {})
        mode = self.cfg.lyrics.mode
        lyrics = (
            None
            if (mode == "transcribe" and lyrics_file is None)
            else self.lyrics(song, lyrics_file)
        )
        if lyrics is None and mode == "official" and not self.cfg.lyrics.asr_fallback:
            raise LyricsNotFound(
                f"no lyrics for {song.name}. Drop a lyrics.txt / lyrics.lrc into {song.root} "
                "(or pass --lyrics FILE, --lyrics-mode transcribe, or --asr) and run again."
            )
        stems = self.separate(song)
        if mode in ("verify", "transcribe") and lyrics_file is None:
            existing_src = song.lyrics_source() or ""
            if self.forced("lyrics") or not existing_src.startswith(f"gemini:{mode}"):
                lyrics = self.gemini_lyrics(song, stems, draft=lyrics)
        if lyrics is None:
            lyrics = self.asr(song, stems)
        aln = self.align(song, lyrics, stems)
        if mode in ("verify", "transcribe") and lyrics_file is None:
            cur_src = song.lyrics_source() or ""
            if self.forced("lyrics") or not cur_src.endswith(":filled"):
                updated_lyr = self.fill_uncovered_lyrics(song, stems, lyrics, aln)
                if updated_lyr is not None:
                    lyrics = updated_lyr
                    aln = self.align(song, lyrics, stems)
        self.attribute_singers(song, stems, aln)
        self.diarize(song, stems)
        outputs = self.render(song, stems)
        flagged = low_confidence(
            aln.lines, self.cfg.align.low_confidence, self.cfg.align.low_word_confidence
        )
        return MakeResult(song=song, outputs=outputs, alignment=aln, flagged=flagged)
