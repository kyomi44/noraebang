"""Configuration. Defaults live here; override in ./deepcuts.toml or ~/.config/deepcuts/config.toml.

See deepcuts.example.toml for a commented copy of every option.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr


def expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


class SeparationConfig(BaseModel):
    backend: Literal["local", "mvsep"] = "local"
    vocal_model: str = "vocals_mel_band_roformer.ckpt"
    """Step 1: mix -> vocals + instrumental. Top vocal SDR in audio-separator's own benchmark;
    `audio-separator --list_models` shows alternatives (e.g. model_bs_roformer_ep_317_sdr_12.9755.ckpt)."""
    karaoke_models: list[str] = Field(
        default_factory=lambda: [
            "mel_band_roformer_karaoke_becruily.ckpt",
            "mel_band_roformer_karaoke_gabox.ckpt",
            "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        ]
    )
    """Step 2: vocals -> lead + backing. Tried in order until one loads."""
    backing: Literal["keep", "remove"] = "keep"
    """keep = harmonies/backing vocals stay in the karaoke track (how real karaoke tracks sound)."""
    auto_remove_leaking_backing: bool = True
    """When backing='keep', automatically fall back to clean instrumental.wav if the karaoke
    lead/backing splitter routed main lead vocals into backing.wav (common on reverby/double-tracked
    indie tracks)."""
    model_dir: Path = Path("~/.cache/deepcuts/models")
    overlap: int | None = 2
    """RoFormer chunk overlap. None = each model's own default, which is 8 for the becruily
    karaoke model: measured on an L4/A10, 2 cut that pass from 153 s to 27 s for a 3-minute
    song, with the stems within ~30 dB SDR of the overlap-8 result. 8 = best seams, slowest."""


class MvsepConfig(BaseModel):
    """Remote separation on mvsep.com (top of the leaderboards, needs an API token)."""

    api_token_env: str = "MVSEP_API_TOKEN"
    base_url: str = "https://mvsep.com/api"
    vocals_sep_type: int = 40  # BS Roformer (vocals, instrumental)
    vocals_add_opt1: str = "81"  # model version; run `deepcuts mvsep-algorithms roformer` for newer
    karaoke_sep_type: int = 49  # MVSep Karaoke (lead/back vocals)
    karaoke_add_opt1: str = "6"
    output_format: int = 2  # 2 = FLAC 16-bit (smaller uploads/downloads than WAV)
    poll_seconds: float = 5.0
    timeout_minutes: float = 30.0


class WorkerConfig(BaseModel):
    """Self-hosted LAN/Tailscale GPU worker (e.g. spare RTX 2080 PC running `deepcuts worker`)."""

    url: str = "http://127.0.0.1:8787"
    token_env: str = "DEEPCUTS_WORKER_TOKEN"
    timeout: float = 1200.0


class ModalConfig(BaseModel):
    """Serverless GPU on modal.com for separation + alignment (compute = "modal")."""

    gpu: str | list[str] = Field(default_factory=lambda: ["L4", "A10G", "T4"])
    """GPU type, or a priority list Modal falls back through when the first is busy (a busy L4
    queue was seen to add ~4 min to a cold start). L4 ~$0.80/h, A10G ~$1.10/h, T4 ~$0.59/h."""
    scaledown_window: int = 120
    """Seconds a GPU container stays warm after a call, so align reuses separate's container."""
    timeout: int = 1200


class LyricsConfig(BaseModel):
    sources: list[Literal["lrclib", "syncedlyrics"]] = Field(
        default_factory=lambda: ["lrclib", "syncedlyrics"]
    )
    syncedlyrics_providers: list[str] = Field(
        default_factory=lambda: ["Lrclib", "Musixmatch", "NetEase", "Megalobiz"]
    )
    duration_tolerance: float = 3.0
    """Seconds of slack when matching LRCLIB entries to your file's duration."""
    asr_fallback: bool = False
    """Transcribe the vocal stem when no lyrics are found anywhere."""
    asr_backend: Literal["whisperx", "echora_kiki"] = "whisperx"
    """Standalone ASR backend used by `asr_fallback` (`'whisperx'` legacy default, or `'echora_kiki'` Phase 13 singing-trained transcriber)."""
    asr_model: str = "large-v3"
    echora_kiki_model_dir: str = ""
    """Optional path to local `hcxlabs/echora-kiki` checkpoint; empty auto-discovers `~/.cache/deepcuts/phase12/models/echora-kiki`."""
    echora_kiki_python: str = ""
    """Optional isolated Python interpreter for Phase 13 `echora-kiki`; empty auto-discovers `~/.cache/deepcuts/phase12/venv/bin/python`."""
    echora_kiki_threads: int = 4
    """CPU thread count for isolated `echora-kiki` worker inference."""
    mode: Literal["official", "verify", "transcribe"] = "official"
    """official = published LRCLIB/syncedlyrics; verify = audio-verify published lyrics against
    vocals.wav via Gemini (fixes live variations, drops phantom echoes & fake phonetic filler);
    transcribe = transcribe directly from vocals.wav via Gemini."""
    gemini_model: str = "gemini-3.5-flash"
    gemini_api_key_env: str = "GEMINI_API_KEY"


class AlignConfig(BaseModel):
    aligner: Literal["qwen3", "ctc", "whisperx"] = "qwen3"
    stem: Literal["vocals", "lead"] = "vocals"
    """Which stem to align against. 'vocals' keeps double-tracked/reverbed lead vocals that
    karaoke lead/backing models can otherwise route to 'backing'."""
    strategy: Literal["islands", "auto", "global", "anchored"] = "islands"
    """islands: vocal-island VAD+F0 segmentation -> coarse ASR structural match -> fine chunk
    alignment -> F0/onset polishing. Legacy strategies: auto | global | anchored."""
    device: str = "auto"
    batch_size: int = 8
    ctc_model: str | None = None
    """HF model id for ctc-forced-aligner. None = MahmoudAshraf/mms-300m-1130-forced-aligner."""
    qwen3_model: str | None = None
    """HF model id for Qwen3-ForcedAligner. None = Qwen/Qwen3-ForcedAligner-0.6B."""
    use_vad: bool = True
    """Use Silero VAD (when installed) alongside energy to reject instrumental bleed."""
    use_f0: bool = True
    """Use SwiftF0 vocal pitch voicing (when installed) for island detection and note holds."""
    coarse_asr: bool = True
    """Run fast ASR on vocal islands only to match lines structurally before fine alignment."""
    coarse_asr_model: str = "large-v3-turbo"
    island_merge_gap: float = 1.2
    """Merge vocal runs separated by at most this many seconds into one singing island."""
    island_min_dur: float = 0.25
    """Drop isolated vocal blips shorter than this many seconds."""
    island_pad: float = 0.15
    """Symmetric edge padding (seconds) added around each vocal island."""
    onset_snap_ms: int = 60
    """Snap word starts toward the nearest strong vocal onset within +/- this many ms (0 = off)."""
    window_pad_before: float = 0.5
    window_pad_after: float = 0.8
    min_word_dur: float = 0.08
    max_word_dur: float = 6.0
    gap_close: float = 0.15
    """Gaps shorter than this between words in a line are closed; longer breaths pause the wipe."""
    legato_gap_close: bool = True
    """Also close intra-line gaps up to 0.6s when vocal activity stays continuous (smooth legato
    wipe without zip-stop stutter, while real breaths still pause the wipe)."""
    low_confidence: float = 0.35
    """Lines whose mean word confidence is below this are flagged in `report` and the editor."""
    low_word_confidence: float = 0.2
    """...and so are lines with any single word below this. Calibrated on a real song: lines
    with overlapping second voices scored 0.4-0.6 on average (unflagged) but had words at
    0.01-0.19, while cleanly aligned lines never had a word below 0.29."""
    silence_rel_db: float | None = 35.0
    """Vocal activity = within this many dB of the stem's loud level. Word ends are stretched
    through active audio (held notes) but never into silence. None = keep raw spans."""
    silence_hangover: float = 0.08
    """Seconds of grace around vocal activity, kept tight so reverb tails don't drag highlights."""
    use_selector: bool = False
    """Run the frozen multi-candidate two-stage selector (Cold + Anchored + SwiftF0 + 4.1A-D + P1A + P1B.2 + P2 Consensus + Dual-Head Viterbi)."""
    selector_model: str = "evals/models/phase591_two_stage_selector_frozen.json"
    """Path to the SHA-256-verified FrozenSelectorBundle v2 JSON used when `use_selector=True`."""
    use_phrase_repair: bool = False
    """Run Phase 5.7 connected mandatory-LCS Cohere Nano phrase repair after base/selector alignment."""
    phrase_repair_mode: Literal["p1b", "selective_p2", "p1b_with_selective_p2"] = (
        "p1b_with_selective_p2"
    )
    """'p1b': full-song Nano draft; 'selective_p2': high-safety selective island-windowed Nano; 'p1b_with_selective_p2': P1b draft + selective P2 second opinion & >500ms disagreement review queue."""
    cohere_model_id: str = "CohereLabs/cohere-transcribe-2.0-nano"
    """Hugging Face model ID for Cohere Transcribe 2.0 forced + verbatim free-ASR phrase repair."""
    phrase_repair_disagreement_review_ms: float = 500.0
    """Onset disagreement threshold (ms) between P1b and selective P2 that queues a phrase for human Studio review."""
    use_sustained_release_repair: bool = True
    """Refine prematurely truncated line-final Cohere Nano word releases using unbroken voiced-pitch/SBR vowel sustain."""
    use_all_line_sustained_release_repair: bool = False
    """Phase 5.9A: Allow `propose_sustained_vowel_release_candidates` to extend truncated sustained vowel endings on unswitched baseline lines as well as Cohere-switched lines."""
    use_dual_lane_alignment: bool = False
    """Phase 5.8: Independently re-align trailing `(parenthetical)` backing words on `backing.wav` and extend sustained polyphonic lead holds on `lead.wav`."""
    use_ungated_solo_rescue: bool = False
    """Phase 5.9D: Recover non-parenthetical solo phrases silenced by `choir_gated` (`lead.wav` dead across the inter-neighbor window while `vocals.wav` carries sustained `SwiftF0` voicing)."""
    use_phase59_opening_repair: bool = False
    """Phase 5.9B/C: Apply CTC-melisma-guarded Cohere Nano opening-word repairs (`350-2000ms` confirmed by local window) and queue release-preserved whole-phrase Nano proposals for Studio `ALT` review."""
    use_phase59_recipe: bool = False
    """Phase 5.9.1: Execute the unified canonical post-selector recipe (`selective_p2 -> dual_lane -> 5.9A all_line_releases -> 5.9D ungated_solo -> 5.9B/C opening_and_queue`) shared identically with blind freeze, Studio export, and benchmark."""
    enrich_alt_interior_holds: bool = True
    """Phase 5.9.1: Enrich queued `NANO PHRASE ALT` proposals with interior phonetic gap recovery and unbroken-voicing interior release holds."""
    use_phase621a_intraphrase_onsets: bool = False
    """Phase 6.2.1A (opt-in challenger; `False` keeps Phase 5.9.1 as active production reference): Hardened cross-encoder referee intra-phrase onset fusion using identical selective window budget."""
    use_phase621b_sustained_releases: bool = False
    """Phase 6.2.1B (opt-in experimental arm): Phonetic + pitch + next-ASR-token guarded sustained-vowel release extension across interior and final words."""
    use_phase621c_intraphrase_alt_queue: bool = False
    """Phase 6.2.1C (opt-in surgical preview): Attach surgical sub-span `INTRA-PHRASE ALT` proposals in Studio without overriding CTC-vetoed words or untouched word curves."""
    use_phase621_production_recipe: bool = False
    """Promoted Phase 6.2.1 production recipe: executes canonical Phase 5.9.1 post-selector recipe + `6.2.1A` hardened onset fusion + `6.2.1C` surgical `INTRA-PHRASE ALT` Studio preview while keeping `6.2.1B` and `6.2.2` explicitly opt-in."""
    use_phase622_early_onset_and_seam_fusion: bool = False
    """Phase 6.2.2 (strictly opt-in challenger pending prospective blind evaluation): General post-vocal dead-span rescue, post-silence vocal-entrance snap, and word-body-aware corroborated intra-phrase seam fusion."""
    use_phase72a_guarded_phrase_alts: bool = False
    """Phase 7.2A (opt-in challenger for prospective batch #18-#20; +37/-1, 0 new severe errors across 37 songs): Promote CTC-verified pre-existing `NANO PHRASE ALT` proposals and clear stale curves."""
    use_phase72b_raw_vocal_choir_rescue: bool = False
    """Phase 7.2B (opt-in challenger for prospective batch #18-#20; +3/-0, 0 new severe errors across 37 songs): Recover multi-word phrases displaced when `choir_gated` crushes raw `vocals.wav` by >=18 dB."""
    use_phase82a_corroborated_seam_snap: bool = False
    """Phase 8.2A (opt-in challenger for prospective batch #18-#20): Cross-encoder ASR + Nano + Wav2Vec2 CTC corroborated intra-phrase word-seam and line-entrance snap."""
    use_phase82b_phoneme_melisma_releases: bool = False
    """Phase 8.2B (opt-in challenger for prospective batch #18-#20): Phoneme-guarded melisma- and vibrato-aware sustained vowel release extension."""
    use_phase91_learned_refiner: bool = False
    """Phase 9.1 (historical challenger): LOAO-13 dual-head L2 logistic + inner-LOAO empirical risk-calibrated boundary and release refiner."""
    learned_refiner_model: str = "evals/models/phase91_learned_refiner_frozen.json"
    """Path to the SHA-256-verified FrozenLearnedRefinerBundle JSON used when `use_phase91_learned_refiner=True`."""
    use_phase92_learned_refiner: bool = False
    """Phase 9.2 (opt-in full-edit risk-calibrated challenger): Full-edit onset+release+trim objective, surgical single-word decoupling, whole-edit 1000ms displacement & 300ms silence-crossing guards, plus sustained-note release restoration directly on top of `7.2A+B`."""
    phase92_refiner_model: str = "evals/models/phase92_learned_refiner_frozen.json"
    """Path to the SHA-256-verified FrozenLearnedRefinerBundle JSON used when `use_phase92_learned_refiner=True`."""
    use_phase93_sequence_selector: bool = False
    """Phase 9.3A-nano (opt-in global Viterbi sequence selector challenger; `False` retains 6.2.1A production default): Globally consistent per-lane Viterbi sequence selection over `Phase 9.2` and `Cohere Nano` with 31-feature multi-family protection shields."""
    phase93_selector_model: str = "evals/models/phase93_sequence_selector_frozen.json"
    """Path to the SHA-256-verified FrozenSequenceSelectorBundle JSON used when `use_phase93_sequence_selector=True`."""
    use_phase94_seam_selector: bool = False
    """Phase 9.4 (opt-in singing-seam & consonant-bloom Viterbi sequence selector; `False` retains 6.2.1A production default): Adds 220ms word-body SNR admission, monotonic phonetic-onset Free-ASR cues, consonant-cluster CTC, two-word seam phoneme/pitch features, and post-Viterbi coupled legato hold closure on top of `7.2A+B -> 9.2`."""
    phase94_selector_model: str = "evals/models/phase94_seam_sequence_selector_frozen.json"
    """Path to the SHA-256-verified FrozenSeamSequenceSelectorBundle JSON used when `use_phase94_seam_selector=True`."""
    use_phase95_endpoint_chooser: bool = False
    """Phase 9.5 (opt-in unified decoupled dual-head `(S, E)` per-lane endpoint chooser; `False` retains 6.2.1A production default): Combines Stage 9.4A stop-closure vowel-bloom seam pre-pass with source-deduplicated multi-family `(S, E)` dual-head (`P_good`, `P_harm`) MLP ensembles and per-lane `0.000s`-overlap Viterbi decoding strictly under the production window budget."""
    phase95_chooser_model: str = "evals/models/phase95_endpoint_chooser_frozen.json"
    """Path to the SHA-256-verified FrozenEndpointChooserBundle JSON used when `use_phase95_endpoint_chooser=True`."""
    use_phase96_acoustic_stem_chooser: bool = False
    """Phase 9.6 (opt-in dataset-gain-invariant stem-dominance, guarded acoustic-boundary & dual-view endpoint chooser; `False` retains 6.2.1A production default): Combines song-centered `lead - backing` dominance z-curves, candidate-specific `END` CTC-DP/blank/foreign features, guarded physics-grounded boundary generation, and `0.50` Absolute + Within-Word Contrastive dual-view ensembles."""
    phase96_chooser_model: str = "evals/models/phase96_acoustic_stem_chooser_frozen.json"
    """Path to the SHA-256-verified FrozenAcousticStemChooserBundle JSON used when `use_phase96_acoustic_stem_chooser=True`."""
    use_phase97_joint_span_seam_viterbi: bool = False
    """Phase 9.7 (opt-in vocal-mass-conserving joint span `(S, E)` & inter-word seam `(E_{k-1}, S_k)` Viterbi rescorer; `False` retains 6.2.1A production default): Replaces purely factorized marginal endpoint potentials with learned 2D span and seam dual-head ensembles inside exact bipartite per-lane Viterbi DP."""
    phase97_viterbi_model: str = "evals/models/phase97_joint_span_seam_frozen.json"
    """Path to the SHA-256-verified FrozenJointSpanSeamBundle JSON (cryptographically bound to `phase96_chooser_model`) used when `use_phase97_joint_span_seam_viterbi=True`."""
    use_phase98_clean_evidence_viterbi: bool = False
    """Phase 9.8 (opt-in clean-evidence, nested-upstream & inner-3-fold artist-OOF stacked joint span/seam Viterbi chooser; `False` retains 6.2.1A production default): Masks uncovered window evidence (`win=NaN`), unifies strict-141 `6.2.2` + Singing-CTC Viterbi generation across benchmark/freeze/runtime, uses per-stem 15th-percentile gain-invariant breath floors, and calibrates anchor-regime `(tau_anchored, tau_anchor_free)` + `>0.57s` abandoned-voiced hinge."""
    phase98_viterbi_model: str = "evals/models/phase98_clean_evidence_viterbi_frozen.json"
    """Path to the self-contained SHA-256-verified FrozenCleanEvidenceViterbiBundle JSON used when `use_phase98_clean_evidence_viterbi=True`."""
    use_phase99_connected_phrase_optimizer: bool = False
    """Phase 9.9 (opt-in connected-phrase & soft-neighbor subspan optimizer on top of Phase 9.8; `False` retains 6.2.1A production default): Evaluates coherent multi-word subspans (`2 <= L <= 5`) and gentle `<= 240ms` soft-neighbor trims/shifts via a whole-edit consequence dual-head MLP ensemble and 1-word-buffered exact per-lane interval-scheduling DP."""
    phase99_phrase_model: str = "evals/models/phase99_connected_phrase_frozen.json"
    """Path to the SHA-256-verified FrozenConnectedPhraseBundle JSON (cryptographically bound to `phase98_viterbi_model`) used when `use_phase99_connected_phrase_optimizer=True`."""
    use_phase101_mbr_lattice: bool = False
    """Phase 10.1 (opt-in de-corrupted 5-cluster lineage, corrob-aware relative harm/severe & scale-preserving 25ms micro-clone 2D `(160ms, 240ms)` Linear MBR lattice decoder; `False` retains 6.2.1A production default)."""
    phase101_mbr_lattice_model: str = "evals/models/phase101_mbr_lattice_frozen.json"
    """Path to the self-contained SHA-256-verified FrozenPhase101MbrLatticeBundle JSON used when `use_phase101_mbr_lattice=True`."""
    use_phase103_dedup_max_marginal: bool = False
    """Phase 10.3 (opt-in experimental challenger pending prospective batch #21+ blind evaluation; `False` retains 6.2.1A production default and `p101_mbr_lattice` as frontier prospective arm): Anchor-free `('cold', 'anc')` pure cluster-vote de-duplication + factored `max-sum` max-marginal 2D `(160ms, 240ms)` MBR lattice decoder."""
    phase103_dedup_max_marginal_model: str = "evals/models/phase103_dedup_max_marginal_frozen.json"
    """Path to the self-contained SHA-256-verified FrozenPhase103DedupMaxMarginalBundle JSON used when `use_phase103_dedup_max_marginal=True`."""
    use_phase104_lineage_coherence: bool = False
    """Phase 10.4 (opt-in experimental challenger pending prospective batch #21+ blind evaluation; `False` retains 6.2.1A production default and `p101_mbr_lattice` as frontier prospective arm): Anchor-free coherent non-base lineage seam coupling (`eta_coh_nonbase = 0.14`, `coh_tol_ms = 25`) inside factored `max-sum` 2D `(160ms, 240ms)` Max-Marginal MBR lattice decoding."""
    phase104_lineage_coherence_model: str = (
        "evals/models/phase104_anchorfree_lineage_coherence_frozen.json"
    )
    """Path to the self-contained SHA-256-verified FrozenPhase104LineageCoherenceBundle JSON used when `use_phase104_lineage_coherence=True`."""
    use_phase105_zero_encoder_damping: bool = True
    """Phase 10.5 (active default MBR lattice timing decoder alongside `use_mixed_performance_lattice=True`, promoted after `8/8` retrospective qualification and prospective Batch #21+ ear-check on *Alvvays — Bored in Bristol*): Zero-encoder (`c == 0`) frame-heuristic prior & MBR multiplicity damping (`c0_ac_mult = 0.50`, `eta_c0_pen = 0.035`) + anchor-free coherent non-base lineage seam coupling (`eta_coh_nonbase = 0.14`, `coh_tol_ms = 25`) inside factored `max-sum` 2D Max-Marginal MBR lattice decoding."""
    phase105_zero_encoder_damping_model: str = (
        "evals/models/phase105_zero_encoder_damping_frozen.json"
    )
    """Path to the self-contained SHA-256-verified FrozenPhase105ZeroEncoderDampingBundle JSON used when `use_phase105_zero_encoder_damping=True`."""
    use_phase113_symmetric_backbone: bool = False
    """Phase 11.3 (opt-in `8/8`-retrospective-qualified challenger pending prospective ear-check; `False` retains active `Phase 10.5 + Mixed Performance Lattice` default): Strictly base-blind, `±12 dB` stale-floor gain-invariant multi-partner CTC DP symmetric `1D->2D` backbone (`L2_v1_dpFix_a50`) composed with Phase 11.1 `Pillar B` Voiced-Sustain Protector/Extender (`0` new decoder hyperparameters)."""
    phase113_symmetric_backbone_model: str = "evals/models/phase113_symmetric_backbone_frozen.json"
    """Path to the self-contained SHA-256-verified FrozenPhase113SymmetricBackboneBundle JSON used when `use_phase113_symmetric_backbone=True`."""
    use_phase12_singing_aligner: bool = False
    """Phase 12 (opt-in singing-trained full-mix forced-alignment backbone; `False` retains active `Phase 10.5 + Mixed Performance Lattice` default): Replaces speech-trained aligner cascades with `echora-kara` (`700m-muq` / `300m`) on the full mix composed with frozen Phase 11.1 `Pillar B` voiced-sustain release physics."""
    phase12_singing_model_dir: str = ""
    """Local path or Hugging Face model ID for `echora-kara` (e.g. `hcxlabs/echora-kara-700m-muq` or local directory) when `use_phase12_singing_aligner=True`."""
    phase12_singing_fusion: Literal["auto", "on", "off"] = "auto"
    """MuQ musical-context fusion mode for `echora-kara` (`'auto'` enables fusion when `phase12_singing_fusion_model` is set or model dir indicates MuQ)."""
    phase12_singing_fusion_model: str = ""
    """Optional local path or HF ID for `OpenMuQ/MuQ-large-msd-iter` used when `phase12_singing_fusion` resolves to `'on'`."""
    phase12_singing_python: str = ""
    """Optional path to an isolated Python interpreter with `echora_kara` + `torch` installed; empty runs in the active environment."""
    phase12_singing_lid_model: str = ""
    """Optional path to fastText `lid.176.ftz` passed via `ECHORA_KARA_LID_MODEL` for `v3-sung` lyrics normalization."""
    phase12_enable_pillar_b: bool = True
    """Compose frozen Phase 11.1 `Pillar B` Voiced-Sustain Release Extender on separated vocal stems after Phase 12 full-mix alignment."""
    phase12_enable_lane_background_head: bool = True
    """Route words explicitly stamped `Word.acoustic_lane == 1` (never editorial parentheses) through `echora-kara`'s background head."""
    phase12_consensus_mode: Literal["off", "auto", "two_model", "three_model"] = "auto"
    """Phase 12.2 multi-singing-model consensus mode (`'auto'` runs 3-model `700m-muq + 300m + w2v-bert` when installed locally, falling back cleanly to 2-model or single-model)."""
    phase12_secondary_model_dir: str = ""
    """Optional explicit path to secondary `echora-kara-300m` model for Phase 12.2 consensus; empty auto-discovers under `~/.cache/deepcuts/phase12/models/echora-kara-300m`."""
    phase12_w2vbert_model_dir: str = ""
    """Optional explicit path to `w2v-bert-2.0-music-lyrics-ctc` model for Phase 12.2 3-model consensus; empty auto-discovers under `~/.cache/deepcuts/phase12/models/w2vbert_music_ctc`."""
    phase12_enable_vocable_guard: bool = True
    """Phase 12.2 strict vowel-only `SwiftF0` vocable collapse guard (fires only when >=3 contiguous consonant-free vowel vocables collapse to <=25% of >=2.5s active voiced singing)."""
    phase12_enable_clean_stem_tail_trim: bool = True
    """Phase 12.3 body-verified, RoFormer-gate-safe clean-stem unvoiced-silence tail trimmer on separated `vocals.wav`."""
    phase12_enable_crush_seam_rescue: bool = True
    """Phase 12.4 outer-anchor guarded floor-crush interior seam rescue via clean-stem `w2v-bert`."""
    phase12_enable_clean_stem_secondary: bool = True
    """Phase 12.5 hybrid full-mix + clean-stem ensemble: route secondary `echora-kara-300m` onto separated `vocals.wav` when available while keeping primary `700m-muq` and `w2v-bert` on full-mix `audio.wav`."""
    phase12_enable_singing_held_note_extender: bool = True
    """Phase 12.6 singing-native held-note release physics: extends premature vowel/sonorant cutoffs across wide gaps using clean-stem voicing + `w2v-bert` CTC blank confirmation."""
    use_phase13_gap_reconciler: bool = False
    """Phase 13 (opt-in alongside `use_phase12_singing_aligner=True`): Strictly additive uncovered-sung-gap recovery using `hcxlabs/echora-kiki` + same-song official repeat snapping (`0` auto-mutation of existing official lines, `±12 dB` gain-invariant)."""
    reconcile_uncovered_lead_vocals: bool = False
    """Phase 9.5D (opt-in foreground-lead vocal & vocalization reconciler; `False` preserves fixed-transcript benchmark parity): Reconstructs missing foreground-lead vocal lines (`lead.wav - backing.wav >= +5.0 dB` and `SwiftF0 f0_confidence >= 0.80`) inside uncovered `>= 2.4s` gaps."""
    use_mixed_performance_lattice: bool = True
    """Phase 11.0 (active default unified pre-alignment Stream-0 + Stream-1 mixed performance lattice, promoted after 37-song `LOAO-13` verification and prospective Batch #21+ ear-check on *Alvvays — Bored in Bristol*): Reconciles Official lyrics against dual-stem (`lead.wav` / `backing.wav`) acoustics, Wav2Vec2 CTC posteriors, and verbatim Free-ASR chunks, stamps a complete `(role, acoustic_lane)` response map (`0` vs `1`), and records elided tokens in `official_provenance.json`."""

    _explicit_overrides: set[str] = PrivateAttr(default_factory=set)

    def model_post_init(self, __context: Any) -> None:
        if isinstance(__context, dict) and "_explicit_align_overrides" in __context:
            raw_exp = __context.get("_explicit_align_overrides") or set()
            self._explicit_overrides = {
                str(k) for k in raw_exp if str(k) in type(self).model_fields
            }
        elif isinstance(__context, dict) and __context.get("_from_toml"):
            # Values in TOML matching AlignConfig defaults (e.g. copied deepcuts.example.toml) are
            # NOT treated as explicit runtime overrides; non-default TOML values ARE recorded.
            non_defaults: set[str] = set()
            for fname in self.model_fields_set:
                finfo = type(self).model_fields.get(fname)
                if finfo is None:
                    continue
                default_val = (
                    finfo.default_factory()  # type: ignore[call-arg]
                    if finfo.default_factory is not None
                    else finfo.default
                )
                if getattr(self, fname) != default_val:
                    non_defaults.add(fname)
            self._explicit_overrides = non_defaults
        else:
            self._explicit_overrides = set(self.model_fields_set)

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name in type(self).model_fields:
            self._explicit_overrides.add(name)

    def model_copy(
        self,
        *,
        update: dict[str, Any] | None = None,
        deep: bool = False,
    ) -> AlignConfig:
        copied = super().model_copy(update=update, deep=deep)
        merged_overrides = set(self._explicit_overrides)
        if update:
            merged_overrides.update(k for k in update if k in type(self).model_fields)
        object.__setattr__(
            copied, "__pydantic_private__", {"_explicit_overrides": merged_overrides}
        )
        return copied

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlignConfig):
            return NotImplemented
        return self.__dict__ == other.__dict__


class DiarizeConfig(BaseModel):
    enabled: bool = False
    model: str = "pyannote/speaker-diarization-community-1"
    hf_token_env: str = "HF_TOKEN"
    num_speakers: int | None = 2
    both_ratio: float = 0.35
    """A line becomes "AB" when the 2nd singer covers at least this fraction of it."""


class SingerAttributionConfig(BaseModel):
    """Background, strictly UI-decoupled singer attribution sidecar (`singer_attribution.json`)."""

    enabled: bool = False
    """Opt-in background generation of `singer_attribution.json` after alignment (off by default)."""
    non_blocking: bool = True
    """Never fail `align`, `make`, or `freeze` if optional singer-attribution extraction errors."""
    backend: str = "auto"
    """'auto' = the singing-voice model when it is installed in ~/.cache/deepcuts/voice-models and
    `allow_noncommercial` is set, else 'acoustic_spectral_viterbi_v1'. 'voice_id_v1:<model>' asks for
    one voice model (voicepalette, eres2net, campplus). Or any registered encoder ID."""
    allow_noncommercial: bool = False
    """Permit voice models whose weights are licensed for non-commercial use only (CC BY-NC 4.0)."""
    rosters_path: Path = Path("evals/singer_rosters.json")
    """Human-confirmed artist singer rosters and anchor lines (relative to repo root or absolute)."""
    catalog_link: bool = False
    """Pool clean solo lines across sibling songs by the same artist in `library` (off by default)."""
    max_catalog_siblings: int = 8
    """Maximum sibling tracks by the same artist linked when `catalog_link=True`."""
    stickiness: float = 0.38
    """Sticky Viterbi line-transition self-continuity bonus (nats)."""


class RenderConfig(BaseModel):
    video: bool = True
    width: int = 1920
    height: int = 1080
    fps: int = 30
    font: str = "Arial"
    fonts_dir: Path | None = None
    font_size: int = 76
    bold: bool = True
    outline: float = 4.0
    sung_color: str = "#4FC3F7"
    unsung_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    singer_colors: dict[str, str] = Field(
        default_factory=lambda: {"A": "#4FC3F7", "B": "#F48FB1", "AB": "#CE93D8"}
    )
    cover_intro: bool = True
    """Open on the cover (song folder cover.* image or video, or art embedded in the audio) with
    the title underneath, then fade into the lyrics just before the first line's countdown."""
    cover_fade: float = 1.0
    """Seconds the cover takes to fade out into the lyrics."""
    background: str = "#101014"
    """Behind the lyrics: a hex colour, an image or video path, or "cover" (the song's cover art,
    blurred and dimmed). A background.* file in the song folder (--background FILE) wins."""
    background_dim: float = 0.45
    lead_in: float = 1.2
    """Seconds a line is shown before its first word."""
    hold: float = 0.4
    countdown_gap: float = 6.0
    """Show a 3-2-1 countdown before lines that follow a gap at least this long."""
    instrumental_gap: float = 10.0
    """Show an 'Instrumental' card during breaks at least this many seconds long (0 = off)."""
    instrumental_label: str = "Instrumental"
    title_card: bool = True
    title_duration: float = 6.0
    """Fixed duration (seconds) for the opening cover/title card (shortened if lyrics start sooner)."""
    highlight_lead_ms: int = 0
    """Start every wipe this many ms early. Some singers like ~50-100 ms of warning."""
    guide_vocals: float = 0.0
    """Mix the vocal stem back in at this gain (0.1-0.2 = quiet guide for unfamiliar songs)."""
    crf: int = 20
    preset: str = "veryfast"
    audio_bitrate: str = "320k"


class Config(BaseModel):
    library: Path = Path("~/deepcuts")
    language: str = "eng"
    compute: Literal["local", "modal", "worker", "gcp", "auto"] = "local"
    """Where GPU stages run: 'local', 'modal', 'worker' (LAN/Tailscale GPU), 'gcp' (Cloud Run L4),
    or 'auto' (tries `compute_order` in sequence with automatic failover)."""
    compute_order: list[Literal["worker", "modal", "gcp", "local"]] = Field(
        default_factory=lambda: ["worker", "modal", "gcp"]
    )
    """Failover order when `compute = "auto"` (e.g. free RTX 2080 -> Modal -> GCP credits)."""
    modal: ModalConfig = Field(default_factory=ModalConfig)
    worker: WorkerConfig = Field(default_factory=WorkerConfig)
    gcp: WorkerConfig = Field(
        default_factory=lambda: WorkerConfig(url="", token_env="DEEPCUTS_GCP_TOKEN", timeout=900.0)
    )
    separation: SeparationConfig = Field(default_factory=SeparationConfig)
    mvsep: MvsepConfig = Field(default_factory=MvsepConfig)
    lyrics: LyricsConfig = Field(default_factory=LyricsConfig)
    align: AlignConfig = Field(default_factory=AlignConfig)
    diarize: DiarizeConfig = Field(default_factory=DiarizeConfig)
    singer_attribution: SingerAttributionConfig = Field(default_factory=SingerAttributionConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)

    @property
    def library_path(self) -> Path:
        return expand(self.library)


CONFIG_LOCATIONS = (Path("deepcuts.toml"), Path("~/.config/deepcuts/config.toml"))


def load_config(path: Path | None = None) -> Config:
    if path is not None:
        p = expand(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")
        return Config.model_validate(
            tomllib.loads(p.read_text()),
            context={"_from_toml": True},
        )
    for candidate in CONFIG_LOCATIONS:
        p = expand(candidate)
        if p.exists():
            return Config.model_validate(
                tomllib.loads(p.read_text()),
                context={"_from_toml": True},
            )
    return Config()


def with_overrides(cfg: Config, **dotted: object) -> Config:
    """Return a copy with e.g. ``{"align.aligner": "whisperx"}`` applied; None values are skipped."""
    data = cfg.model_dump()
    explicit_align = set(getattr(cfg.align, "_explicit_overrides", set()))
    for key, value in dotted.items():
        if value is None:
            continue
        if key.startswith("align."):
            _, subkey = key.split(".", 1)
            if subkey in AlignConfig.model_fields:
                explicit_align.add(subkey)
        node = data
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = value
    return Config.model_validate(
        data,
        context={"_explicit_align_overrides": explicit_align},
    )
