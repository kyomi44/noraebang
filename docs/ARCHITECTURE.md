# Architecture

## Principles

- **The song folder is the database.** Everything a stage produces is a plain file in
  `~/deepcuts/<Artist - Title>/`, so you can inspect, edit or delete any of it by hand.
- **Human edits are first-class inputs.** `lyrics.lrc|txt`, `meta.json` and `overrides.json` are
  meant to be edited. Their contents feed the stage fingerprints, so an edit re-runs exactly
  the stages downstream of it.
- **Heavy dependencies are optional and lazy.** Torch, audio-separator, pyannote and whisperx are
  imported inside the stage that needs them. The core (parsing, layout, ASS, editor) installs in
  seconds and is fully unit-tested.
- **Machine output and human corrections never mix.** `alignment.json` is pure aligner output plus
  deterministic post-processing. `overrides.json` is layered on top at render time.

## Stage contracts

| stage | inputs | outputs | cache key |
|---|---|---|---|
| ingest | file / URL | `source.*`, `audio.wav` (44.1k stereo s16), `meta.json` | exists unless `-f ingest` |
| lyrics | meta | `lyrics.lrc` or `lyrics.txt`, `lyrics.source.json` | exists unless `-f lyrics` |
| separate | `audio.wav` | `stems/{vocals,instrumental,lead,backing,karaoke}.wav`, `stems.json` | audio + `[separation]` |
| align | lyrics file, vocal stem | `alignment.json` | lyrics content + stem + `[align]` + language |
| diarize | vocal stem | `diarization.json` (turns) | stem + `[diarize]` |
| render | alignment, overrides, turns, karaoke stem | `out/lyrics.{ass,lrc}`, `out/timing.json`, `out/*.mp4` | all inputs + `[render]` |

## Alignment in detail

The default `islands` strategy decouples *where singing happens*, *which line belongs where*,
and *exact word boundaries* into four stages (supported by both `qwen3` and `ctc` aligners):

```
lead stem ──► [1. islands.py] Energy + Silero VAD + SwiftF0 voicing ──► Vocal Islands
                                                                              │
              [2. coarse.py] Fast ASR on islands only (~2s GPU)               │
                             + fuzzy monotonic DP vs known lyrics             │
                             (LRC = soft prior, not hard window)              │
                                                                              ▼
              [3. qwen3.py / ctc.py] Fine alignment per bounded singing chunk (5-35s)
                                                                              │
                                                                              ▼
              [4. polish.py] F0-bounded holds + vocal-onset snapping + calibrated confidence
                                                                              │
                                                                              ▼
              [postprocess.py] interpolate untimed -> clamp -> monotonic -> close micro-gaps
```

Legacy CTC strategies (`auto`, `global`, `anchored`) remain available via `--strategy auto`
for direct comparison.

### Phase 12 Singing-Trained Full-Mix Backbone & 12.2–12.7 Hybrid Consensus (Opt-In)

When `align.use_phase12_singing_aligner = true` (or via `scripts/run_phase12_song.py`), alignment
replaces the speech-trained cascade with an independent-family hybrid full-mix + clean-stem
singing-trained backbone (`hcxlabs/echora-kara-700m-muq` + `w2v-bert-2.0-music-lyrics-ctc` on
full-mix `audio.wav`, paired with secondary `echora-kara-300m` on separated `stems/vocals.wav`
when available to break correlated dense-mix sibling collapses while staying immune to RoFormer
vocal-gutting) composed with `-24 dB` reverb-gated clean-stem `w2v-bert` release tracking,
independent start/end CTC lag calibration, disagreeing-boundary `(S, E)` 2-of-3 pocket arbitration
(`Phase 12.7`), closed-dead-zone (`0.40s`/`0.45s`) clean-stem-adaptive 3-model consensus,
word-level 2-of-3 start outlier arbitration, outer-anchor guarded floor-crush interior seam rescue,
a strict vowel-only `SwiftF0` vocable collapse guard, frozen Phase 11.1 `Pillar B` voiced-sustain
release physics, phoneme-/loudness-/`w2v-bert`-CTC-blank-guarded singing-native held-note release
extension (`Phase 12.6`), and a body-verified, RoFormer-gate-safe clean-stem unvoiced-silence tail
trimmer:

```
audio.wav (full mix) ─► [phase12_singing_aligner.py] echora-kara-700m-muq + w2v-bert posteriors
stems/vocals.wav     ─► [phase12_singing_aligner.py] echora-kara-300m (clean-stem decorrelation)
                     ─► [phase122_singing_consensus.py] -24dB f0-gated w2v-bert corridor CTC
                        + independent (S, E) lag self-cal + disagreeing-boundary (S, E) 2-of-3 arb
                        + closed-dead-zone 3-model consensus + strict vowel vocable DP
                        + word 2-of-3 start outlier arb + end consensus + anchored crush-seam rescue
                                                           │
stems/{vocals,lead,backing}.wav ─► [phase111_release_physics.py] Pillar B voiced-sustain holds
                                ─► [phase122_singing_consensus.py] singing held-note extender
                                   + body-verified silent tail trim
                                                           │
                                                           ▼
                              alignment.json -> out/studio_room.json (Norae Web Studio UI)
```

Persistent singing weights and worker venv live under `~/.cache/deepcuts/phase12/`
(`models/{echora-kara-700m-muq,MuQ-large-msd-iter,echora-kara-300m,w2vbert_music_ctc,echora-kiki}`,
`resources/lid.176.ftz`, `venv/`) and are auto-discovered whenever `[align]` / `[lyrics]` paths are
left blank. Editorial punctuation, parentheses, `role`, `audio_route`, and `singer` metadata are
stripped prior to phonetic normalization (`0.000000s` editorial invariance); `background_head`
routing and lane-0 single-stream CTC isolation read exclusively from physical `Word.acoustic_lane`.

### Phase 13 Singing-Trained Lyric Transcription & Additive Gap Reconciliation (`phase13_singing_transcriber.py`, Opt-In)

Built on `hcxlabs/echora-kiki` (`0.9B`, Apache-2.0, `MOSS-Transcribe-Diarize` music fine-tune) inside
the same isolated worker environment (zero PyTorch in `deepcuts` core):

- **Standalone singing transcription (`lyrics.asr_backend = "echora_kiki"` or `--transcribe-kiki`):**
  Runs overlapping `60s` (`48s` stride) peak-normalized windows with `SegmentGuard` lexical
  repetition suppression, `stalled_segments` half-window recovery, and midpoint deduplication to
  emit synced `[mm:ss.xx]` LRC lines directly from `vocals.wav` or full mixes (cutting standalone
  WER from `47.19%` to `24.12%` across our 12-song stratified benchmark while eliminating
  instrumental hallucinations).
- **Strictly additive uncovered-gap reconciliation (`align.use_phase13_gap_reconciler = true` or
  `--phase13-gap-reconcile`):** After initial Phase 12 alignment, inserts genuinely uncovered loud
  singing gaps (`best_overlap < 0.30s`, duration `>= 1.0s`, relative vocal loudness `>= -18 dB`
  anchored to the track's own covered-official median for `±12 dB` gain invariance), snapping
  omitted repeats back to exact official wording via same-song self-template matching with a
  length-ratio guard. Existing official lines are never auto-mutated; optional `w2v-bert` CTC
  `ΔLLR` typo candidates are surfaced strictly as non-mutating review diagnostics.

### Layer A — Duet-Aware & RoFormer-Agnostic Vocal Stem Routing (`stem_router.py`)

Post-alignment vocal stem routing decouples **acoustic simultaneity** (`solo_moment` vs
`simultaneous_harmony` / `simultaneous_dual_lane`), **singer identity** (`singer_attribution.json`
or explicit `line.singer`), and **subjective karaoke arrangement** (`audio_route: auto | sing | keep`):

- **Duet co-lead recovery:** When `singer_attribution.json` or explicit `line.singer` confirms
  multiple co-leads (e.g. Jonah + Yaelle on *ear — Ceremony*), solo co-lead phrases misrouted by
  RoFormer into `backing.wav` transfer complementarily into `routed_lead.wav` (`misplaced_duet_colead`)
  while genuine simultaneous non-unison harmonies stay protected on `routed_backing.wav`.
- **Song-level RoFormer-collapse rescue:** When a separator systematically dumps `>= 40%` of an
  unannotated song's solo lines into `backing.wav` (`>= 8` lines, zero harmony), solo lines recover
  automatically while preserving every genuine multi-voice harmony.
- **Orthogonal `ROUTE: KEEP`:** Explicit `audio_route="keep"` recovers `lead -> backing` on any
  lead-dominant solo moment regardless of white vs. purple lyric `role`.
- **Lossless per-singer duet stems:** On duet/ensemble tracks, `export_duet_singer_stems` partitions
  `routed_lead.wav` into `routed_singer_<ID>.wav` + `routed_singer_shared.wav` with exact linear-PCM
  sum conservation (`< 1e-5` residual) while keeping raw stems byte-for-byte immutable.

## Layout

`stages/render/layout.py::schedule` decides row, appear and disappear time for each line. The
same function is ported to `web/player.html`, so the editor preview matches the video frame for
frame. Change one, change both (there's a test for the Python side's invariants).

## Adding things

- **A new aligner:** implement `align(audio, lines, language, strategy) -> (lines, offset)` and
  register it in `stages/align/__init__.py::get_aligner`.
- **A new separation backend:** implement `split(model, src, out_dir, names) -> [paths]`. Output
  names just need to contain the stem label (e.g. `(Vocals)`); `classify_pair` sorts them out.
- **A new output format:** add it to `stages/render/__init__.py::run_render` and `output_paths`.
