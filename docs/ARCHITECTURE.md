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

### Phase 12 Singing-Trained Full-Mix Backbone & 12.2 Multi-Model Consensus (Opt-In)

When `align.use_phase12_singing_aligner = true` (or via `scripts/run_phase12_song.py`), alignment
replaces the speech-trained cascade with an independent-family singing-trained full-mix backbone
(`hcxlabs/echora-kara-700m-muq` + `echora-kara-300m` + `w2v-bert-2.0-music-lyrics-ctc`) composed
with a strict vowel-only `SwiftF0` vocable collapse guard and frozen Phase 11.1 `Pillar B`
voiced-sustain release physics on separated stems:

```
audio.wav (full mix) ─► [phase12_singing_aligner.py] echora-kara-700m-muq + echora-kara-300m
                     ─► [phase122_singing_consensus.py] w2v-bert corridor CTC + lag self-cal
                        + 2-of-3 teleport guard + 50/50 family micro-consensus + vocable DP
                                                           │
stems/{vocals,lead,backing}.wav ─► [phase111_release_physics.py] Pillar B voiced-sustain holds
                                                           │
                                                           ▼
                              alignment.json -> out/studio_room.json (Norae Web Studio UI)
```

Persistent singing weights and worker venv live under `~/.cache/deepcuts/phase12/`
(`models/{echora-kara-700m-muq,MuQ-large-msd-iter,echora-kara-300m,w2vbert_music_ctc}`,
`resources/lid.176.ftz`, `venv/`) and are auto-discovered whenever `[align]` paths are left blank.
Editorial punctuation, parentheses, `role`, `audio_route`, and `singer` metadata are stripped
prior to phonetic normalization (`0.000000s` editorial invariance); `background_head` routing and
lane-0 single-stream CTC isolation read exclusively from physical `Word.acoustic_lane`.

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
