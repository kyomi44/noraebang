# deepcuts 🎤

**Karaoke for deep cuts.** The engine behind [norae](https://no-rae.com) turns a recording you own into a karaoke mix, word-synced lyrics and a video you can sing along to.

[Quickstart](#quickstart) · [The singing models](#the-singing-models) · [Try the singing path](#try-the-singing-path) · [Architecture notes](docs/ARCHITECTURE.md)

## How we build a karaoke track

Turn off the lead vocal. Can you still make out every word of the verse? Now skip to the chorus. When a second voice answers halfway through a held note, is that response still there?

On james K’s *Play*, we want the doubled verse vocal to disappear with the lead and the overlapping response to stay. On Sweet Trip’s *Milk*, keeping the lower harmony gives you someone to sing with. **The recording tells us when each voice sang. Which part you want to sing is a separate decision.**

### 1. Separate the recording and keep the original

We use two Mel-Band RoFormer models. The first separates the instrumental from all the vocals. The second splits those vocals into lead and backing. Each isolated track is called a *stem*. We keep the original mix and the combined vocals so we can listen again if either split goes wrong.

```mermaid
flowchart TD
    M["Original mix"] --> V["Combined vocals"]
    M --> I["Instrumental"]
    V --> L["Estimated lead"]
    V --> B["Estimated backing"]
    M --> A["Align sung words"]
    V --> A
    T["Lyric sheet"] --> A
    L --> R["Optional phrase routing"]
    B --> R
    A --> R
    I --> K["Karaoke mix"]
    R -->|"Voices to keep"| K
    R --> G["Optional guide vocal"]
```

A delay effect can put a second copy of the lead in the backing stem. On Faye Wong’s *Eyes On Me*, we found entire solo lines where the *only* clear copy ended up there. A timing model listening only to the lead would hear near silence.

### 2. Find the right performance of each line

A lyric sheet might be synced to a different recording. Even a perfect match on the words can land on the wrong chorus. We treat line timestamps as clues. On the default path we use energy, voice activity and pitch to locate stretches of singing, then match a rough transcription of each stretch to the lyric sheet.

When one voice answers over a held note, putting both parts in a single queue forces a bad choice. Either the hold gets cut short or the answer comes in late. Our [two-lane alignment](src/deepcuts/mixed_performance_lattice.py) keeps words in order within each part while letting the parts overlap.

By default, **Qwen3** places the supplied words on the combined vocal stem. When Cohere Nano predictions are available, our [timing model](src/deepcuts/phase105_zero_encoder_damping.py) scores possible starts, endings and transitions. We trained it on ear-checked examples so it can take the start of a word from one model and the end from another.

#### The singing models

Our newer [singing path](src/deepcuts/phase12_singing_aligner.py) is **opt-in**. It replaces the default timing path with models trained on singing. Each gives us a different way to check the timing.

| Model | What it hears | Why we use it |
| --- | --- | --- |
| [Echora Kara 700M + MuQ](https://huggingface.co/hcxlabs/echora-kara-700m-muq) | Original mix | Places the words in musical context, even when separation dropped a voice. |
| [Echora Kara 300M](https://huggingface.co/hcxlabs/echora-kara-300m) | Combined vocal stem | Gets a clearer listen when a loud instrument masks the consonant that starts a word. |
| [W2V-BERT music CTC](https://huggingface.co/mrfakename/w2v-bert-2.0-music-lyrics-ctc) | Original mix | Predicts character timing independently. This helps when both Kara models make the same mistake. |

### 3. Decide which timing to trust

We built a [consensus step](src/deepcuts/phase122_singing_consensus.py) on top of those pretrained models. On words where the aligners agree, we measure how late the character predictions tend to arrive. We calibrate starts and endings separately for each song.

That gives us a way to settle disagreements. If the large Kara model jumps a second ahead for a whole phrase, but the isolated vocals and W2V-BERT agree closely, we can follow the smaller model for that phrase. Averaging all three could put the highlight between two sung words.

**Held notes pose a different problem.** Try singing one *ah* over three notes. Now sing *ah, ah, ah* on a single note. Counting pitch changes gets both wrong.

A blank in the character predictions means the model emitted no new letter. The singer might still be holding a vowel. We check pitch, vocal energy and the next sound before extending the highlight. If the aligner squeezes several syllables into the first half-second of a long *ah, ah, ah*, we look for small dips in volume and changes in pitch to find where each syllable begins.

### 4. Catch words the lyric sheet left out

Alignment asks *when did they sing these words?* Transcription asks *what did they sing?* If the lyric sheet skips a refrain, moving timestamps around can only stretch the neighbouring lines into the gap.

With the optional gap check enabled, we compare the first alignment with a separate [Echora Kiki](https://huggingface.co/hcxlabs/echora-kiki) transcription. Our [gap checker](src/deepcuts/phase13_singing_transcriber.py) looks for sustained singing with no lyrics attached, checks possible repeats against the same song, then adds supported phrases and realigns. It leaves existing official lines intact.

### 5. Choose what stays audible

Once the phrases have times, our [stem router](src/deepcuts/stem_router.py) can move a leaked double onto the guide vocal or recover a response that landed in the lead. It uses evidence such as pitch agreement and whether two voices are active together. On duets, knowing who sings each verse also helps us recover a co-lead misclassified as backing.

In norae Studio, **SING** puts the part on the guide you can mute, **KEEP** leaves it audible, and **AUTO** lets the router decide. Changing that choice or a lyric’s colour must never move a word. The router leaves the source stems untouched. Before encoding, the two routed tracks still sum to the original vocals at equal gain.

## How we measure progress

Our [goal](AGENTS.md) is **a song you can sing all the way through on the first try without fixing a word**. A high average can hide the one chorus that comes in a bar early.

For new songs we save first-pass predictions before listening. We compare word starts and endings with ear-checked references, count missing lyrics separately and report good lines broken alongside lines fixed. When testing our learned timing model, we leave entire artists out of training and score their songs. [Automated tests](tests/) check rules such as keeping timestamps fixed when someone changes a lyric’s colour or audio route.

## Quickstart

```bash
# 1. system dependency: ffmpeg built with libass (the default builds from brew and apt include it)
brew install ffmpeg            # or: sudo apt install ffmpeg

# 2. install (Python 3.11–3.13)
git clone https://github.com/kyomi44/noraebang.git deepcuts && cd deepcuts
uv sync --extra separate --extra align-qwen
#   For the alternative MMS/CTC aligner, also include --extra align.
#   NVIDIA GPU: also  uv pip install "audio-separator[gpu]"   (separation is ~20x faster)

# 3. check everything
uv run deepcuts doctor

# 4. go
uv run deepcuts make "$HOME/Music/Stereolab - French Disko.flac"
uv run deepcuts make "https://artist.bandcamp.com/track/..." -a "Artist" -t "Title"   # needs --extra download
```

Songs live in `~/deepcuts/<Artist - Title>/` (configurable). Play the `.mp4` on the TV however you already play YouTube: Chromecast, Plex, a USB stick, or a browser tab.

### Try the singing path

The quickstart uses Qwen3. To try the singing models, install their weights and Python worker separately. See the [runtime layout](docs/ARCHITECTURE.md) for the expected files under `~/.cache/deepcuts/phase12/`. Run `uv run deepcuts doctor` to check what the engine found.

Set these keys under `[align]` in [your configuration](#configuration).

```toml
[align]
use_phase105_zero_encoder_damping = false
use_phase12_singing_aligner = true
phase12_consensus_mode = "auto"
use_phase13_gap_reconciler = false
```

`auto` uses the available models. Choose `"three_model"` to require all three for a comparison. With Echora Kiki installed, set `use_phase13_gap_reconciler = true` to check for omitted phrases.

## No GPU? Use Modal

For the default path, separation and alignment can run on a serverless GPU at [Modal](https://modal.com). Lyrics, rendering and the editor stay on your machine.

```bash
uv sync --extra modal
uv run modal token new                 # once: log in in the browser
uv run deepcuts make song.flac --compute modal
```

Set `compute = "modal"` to make it the default. Use `--compute local` to override it per command. The first run builds the container image and downloads the models into a Modal Volume. GPU availability and song length affect runtime and cost.

The container uses this repository’s stage code and `uv.lock`.

## Sing in the terminal

`player/` is a terminal karaoke player in Rust for songs you've rendered. It plays the karaoke track and shows the lyrics with the same two-row layout, letter-by-letter wipe and 3-2-1 countdowns as the video, and draws the cover art in the terminal during the intro.

```bash
cargo install --path player          # once (Rust from https://rustup.rs)
deepcuts-sing                        # pick a song from your library
deepcuts-sing salem                  # or any unique part of its name
```

| key | action |
|---|---|
| `space` | pause / play |
| `←` `→` | seek 5 s |
| `↑` `↓` | lyrics size: 1 plain text, 2–4 big block letters (`--size 3` to start that way) |
| `[` `]` | previous / next line (with a 1.5 s run-up) |
| `v` | guide vocals on/off (the singer, quietly) |
| `+` `-` | volume |
| `,` `.` | lyrics 20 ms earlier / later, e.g. for Bluetooth latency (`--sync-ms 200` to start that way) |
| `r` / `q` | restart / back to the list |

Big lyrics are drawn with block characters, since a program can't change the terminal's font size (⌘+ / ⌘− in the terminal app still works too). A size that doesn't fit the window steps down, and a long line shrinks on its own rather than getting cut off. Size 4 needs a window about 37 rows tall.

The lyrics follow the audio's own sample clock, so they can't drift from the music. Cover art is drawn in full colour on terminals with truecolor (iTerm2, Ghostty, WezTerm, kitty), and in 256 colours elsewhere (macOS Terminal). It reads `out/timing.json`, so re-render older songs once (`deepcuts render <song> --no-video`) to add the layout data it needs.

## Fixing timing by ear & regression evals

```bash
deepcuts report  "french disko"    # low-confidence lines + split/crammed/stem-leakage health checks
deepcuts inspect "french disko"    # interactive vocal-waveform + syllable-nuclei + word-box plot
deepcuts eval                      # run golden regression specs in evals/golden/ against your library
deepcuts serve   "french disko"    # opens the timing editor in your browser
deepcuts nudge   "french disko" --ms -120            # or shift the whole song
deepcuts nudge   "french disko" --ms 80 --line 12    # ...or a single line
```

`deepcuts report` also runs automatic alignment and stem-separation health checks (`split_line`, `crammed_line`, `runaway_word`, and `lead_in_backing` when the karaoke splitter routes double-tracked lead vocals into `backing.wav`, flagging tracks where `--backing remove` gives a cleaner karaoke mix).

The editor plays the karaoke track with the same two-row layout as the video. Low-confidence lines get a red dot.

| key | action |
|---|---|
| `space` / `←` `→` | play-pause / seek 5 s |
| `↑` `↓` / `⏎` | pick a line / replay it from just before |
| `[` `]` | whole-song offset ±10 ms (`⇧` = ±50) |
| `,` `.` | selected line ±20 ms (`⇧` = ±100) |
| `T` | **tap-sync**: press as the line starts, and it snaps there |
| `V` | toggle guide vocals (hear the singer quietly) |
| `S` / `R` | save to `overrides.json` / save and re-render the video |

Corrections live in `overrides.json`, separate from the machine alignment, so re-aligning never throws away your fixes. If you prefer the wipe to start a hair early, set `render.highlight_lead_ms = 60`.

## Lyrics

We try `--lyrics FILE`, existing `lyrics.lrc` or `lyrics.txt` in the song folder, [LRCLIB](https://lrclib.net), then [syncedlyrics](https://github.com/moehmeni/syncedlyrics) providers with `--extra lyrics`. If those come up empty, `--asr` can transcribe the vocal stem for review. The default backend is [WhisperX](#whisperx). Set `lyrics.asr_backend = "echora_kiki"` for singing transcription.

Lyrics are a plain file you can edit:

```text
[Verse 1]                 ← section headers are dropped (and start a new screen)
@A I walked down to the harbour
@B and I followed you there
@AB we both sang this one  ← duet parts are coloured per singer
(ooh, ooh)                ← parentheticals render in italics

                          ← blank line = stanza break
```

## Separation

| setting | default | notes |
|---|---|---|
| `separation.vocal_model` | `vocals_mel_band_roformer.ckpt` | best vocal SDR in audio-separator's bundled benchmark; `audio-separator --list_models` for alternatives |
| `separation.karaoke_models` | becruily → gabox → aufr33/viperx Mel-RoFormer karaoke | splits lead from backing vocals; tried in order |
| `separation.backing` | `keep` | harmonies stay in the track, like real karaoke. `remove` gives a fully dry instrumental |
| `separation.backend` | `local` | `mvsep` sends jobs to [MVSEP](https://mvsep.com), which hosts the current leaderboard models (needs `MVSEP_API_TOKEN`; `deepcuts mvsep-algorithms roformer` lists model ids) |

## Duets

Tag lines `@A` / `@B` / `@AB` in the lyrics (most reliable), or try `deepcuts make song.flac --diarize` (`--extra diarize` plus a Hugging Face token with the [community-1](https://hf.co/pyannote/speaker-diarization-community-1) terms accepted). Diarization models are trained on speech. They do fine on clearly different voices and badly on stacked harmonies, and manual tags always win.

## WhisperX

WhisperX powers the default `--asr` fallback and the alternative `--aligner whisperx`. It isn't an extra because it pins an older PyTorch, which would hold the separation models back for everyone. If you want it, install it into the same env and accept the downgrade, or keep a second env. Stems are cached on disk, so a second env never re-separates:

```bash
uv pip install whisperx                    # same env (downgrades torch)
uv run --with whisperx deepcuts make song.flac --asr    # or a throwaway overlay env
```

## Outputs (`<song>/out/`)

- `<song> (karaoke).mp4`: 1080p H.264 over a colour, image or looping video (see below), optional `--guide-vocals 0.15`
- **Intro, instrumentals, and background media**: each media slot can be an image *or* a video, in any combination.
  - The intro (`--cover FILE`) opens the video with the title underneath for a fixed duration (`render.title_duration = 6.0` s, shortened if lyrics start sooner). Without one, the art embedded in the audio file is used. Turn it off with `render.cover_intro = false`.
  - Any instrumental break longer than `render.instrumental_gap` (`10.0` s by default, including long intros after the title card) displays an `Instrumental` overlay that fills left-to-right with the highlight colour (`\kf`) as the next lyrics approach.
  - The background (`--background FILE`) sits behind the lyrics for the whole song. Videos loop, their own audio is ignored, and everything is dimmed by `render.background_dim`. `--background cover` uses the cover art, blurred, and `--background '#hex'` a plain colour.
  - Files are saved in the song folder as `cover.*` / `background.*` (you can also drop them there yourself), so re-renders, including from the editor, keep them.
- `lyrics.ass`: the karaoke subtitles (`\kf` wipes), playable over the stems in mpv/VLC
- `lyrics.lrc`: enhanced LRC with word timestamps
- `timing.json`: everything, for building your own player

## Configuration

Copy [deepcuts.example.toml](deepcuts.example.toml) to `./deepcuts.toml` or `~/.config/deepcuts/config.toml`. Most options also have CLI flags (`deepcuts make --help`).

## Project layout

```
src/deepcuts/
  cli.py                              commands for making, editing and evaluating songs
  pipeline.py                         stage orchestration + caching
  mixed_performance_lattice.py        overlapping vocal parts and lyric reconciliation
  phase105_zero_encoder_damping.py    learned timing decisions on the default path
  phase12_singing_aligner.py          full-mix and vocal-stem singing alignment
  phase122_singing_consensus.py       timing agreement, held notes and repeated syllables
  phase13_singing_transcriber.py      singing transcription and missing phrases
  stem_router.py                      phrase-level guide and backing mixes
  evals.py                            timing and stem checks against reference songs
  config.py models.py workspace.py audio.py text.py
  stages/
    ingest.py         file/URL -> audio.wav + meta.json
    lyrics/           LRCLIB client, LRC parser/writer, ASR fallback
    separate/         audio-separator (local) and MVSEP (remote) backends
    align/            vocal islands (VAD+F0), coarse ASR match, Qwen3/CTC/WhisperX aligners, F0 polish
    diarize.py        pyannote turns -> singer per line
    render/           layout, ASS karaoke, ffmpeg video
  serve.py web/       browser timing editor
evals/golden/         golden regression specs for real tracks (no audio committed)
tests/                pure-logic tests + an ffmpeg render smoke test
docs/ARCHITECTURE.md  stage contracts and design notes
CLAUDE.md             context for Claude Code sessions (decisions, gotchas, next steps)
```

```bash
uv sync --extra dev && uv run pytest && uv run ruff check
```

## Prior art and credits

- **[karaoke-gen](https://github.com/nomadkaraoke/karaoke-gen)** by Nomad Karaoke is a mature end-to-end pipeline with a similar goal, and well worth trying. deepcuts focuses on sung word boundaries, overlapping voices and control over which parts stay audible.
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator): separation models and runtime
- [Qwen3-ForcedAligner](https://github.com/QwenLM/Qwen3-ASR): singing-capable audio-language forced alignment (Apache 2.0)
- [ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner): MMS forced alignment (~1,100 languages)
- [Silero VAD](https://github.com/snakers4/silero-vad), [SwiftF0](https://github.com/lars76/swift-f0), [faster-whisper](https://github.com/SYSTRAN/faster-whisper): vocal-island detection and coarse island ASR
- [LRCLIB](https://lrclib.net): community synced lyrics
- [pyannote.audio](https://github.com/pyannote/pyannote-audio), [WhisperX](https://github.com/m-bain/whisperX), [MVSEP](https://mvsep.com)

## Licences and fair play

The code is MIT. Model weights carry their own licences. Notably, the MMS aligner checkpoint is **CC BY-NC 4.0** (fine for singing with friends, not for a commercial product), whereas `Qwen3-ForcedAligner-0.6B` is **Apache 2.0**. Use audio you own, and keep the karaoke versions for private use.

## Known limits

A loud double can mask a quieter harmony on the same stem. Two singers in unison can also be hard to distinguish from a single singer with a delay effect. Listen to the karaoke mix with the guide muted, especially where voices cross. Use `deepcuts report` to find lines worth checking and `--backing remove` if you want the instrumental alone.

## Roadmap

- [ ] Party mode: queue + full-screen player for the TV, phones as remotes (the editor's renderer is most of it)
- [ ] Key/pitch shift per singer (rubberband) without re-separating
- [ ] Syllable-level wipes for melismas (split words across sung notes using pitch onsets)
- [x] ASR cross-check that flags lines where the fetched lyrics don't match what's sung (Stage 2 coarse island ASR + calibrated confidence)
- [ ] Batch mode over a folder or playlist; CDG+MP3 export for hardware machines
- [x] Japanese/Chinese lyrics: supported natively via `--aligner qwen3` (per-character span mapping back to lyric words)
