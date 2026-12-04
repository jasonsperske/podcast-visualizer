# Podcast Visualizer

Make a hosted podcast page more than an `<audio>` tag with a playhead over a
waveform. Podcast Visualizer turns an existing MP3 into a **speaker track
file**: a small, timecoded record of who is speaking, how loudly, and when the
music comes up. Its React components then use that file to animate each host
in sync with playback, so listeners can *see* the conversation.

![The studio playing an episode: Hank is speaking, so Hank's card is lit and its bars move while the other speakers' stay flat. Below, the per-speaker activity lanes and the editable timeline; on the right, the speaker list and suggested corrections.](docs/editor.png)

## What's in this repo

| Part | Where | What it does |
|---|---|---|
| **Track generator** | `analyzer/` (Python, `podviz`) | Builds a speaker track file (`.viz.json`) from prerecorded audio. With a multitrack recording (one file per mic) it just measures each track's levels, no ML. From a finished MP3 it separates voices from music and works out who speaks when. |
| **Studio** | `web/src/demo/`, `web/server/` | A local web app for cleaning up and refining track files: name speakers, mark tracks as speaker or background, merge, fix mislabeled stretches, and train voice profiles so later episodes come out right. |
| **Components** | `web/src/lib/` (React) | Drop-in visualizers for your podcast's site, driven by a track file and synced to your existing `<audio>` element. |

## Why

Most hosted podcast pages offer a play button and a scrubbable waveform. That
shows *that* sound is playing, but nothing about the people making it. A
track file per episode lets the page show who has the floor, when someone
jumps in, when two hosts talk over each other, and when the music swells.
That makes the page livelier for everyone, and much easier to follow for
listeners who are deaf or hard of hearing.

A few choices follow from that goal:

- **Works with the MP3s you already have.** No re-recording or separate
  microphone tracks: the generator separates speakers from the finished mix.
  If you do have per-speaker stems, it can use those instead.
- **The heavy lifting happens once, offline.** Separating voices well needs
  large ML models (Demucs, pyannote). Running them ahead of time means the
  player only reads a small precomputed file (about 100 KB per speaker per
  hour) and syncs it to the audio. It runs on any phone, with no audio
  processing in the browser.
- **The original audio is untouched.** The browser plays your normal MP3; the
  visuals are a separate layer you can drop onto an existing player.
- **Machines get it mostly right; people fix the rest.** Diarization
  confuses similar voices and splits one person into two. The studio makes
  corrections quick, and `podviz tune` learns each person's voice from them,
  so recurring hosts are recognised and named automatically in later episodes.
- **Every speaker is styleable on its own.** The components expose plain CSS
  hooks (colors, `data-active`, a `--pv-level` variable), so a site can give
  each host their own color, avatar, or animation.

## How it works

```
 episode.mp3 ──► analyzer (offline, Python)  ──► episode.viz.json ──┐
                  demucs: voices | background                       │
                  pyannote: split voices per speaker                ▼
                  per-stem levels @ N fps, uint8      <audio src="episode.mp3">
                                                      <SpeakerVisualizer> (React)
                                                        <TrackVisualizer track="SPEAKER_00"/>
                                                        <TrackVisualizer track="SPEAKER_01"/>
                                                        <TrackVisualizer track="background"/>
```

1. **Generate** a track file. If you have the multitrack session, run
   `podviz multitrack` on the per-mic files: each file is already one
   speaker, so it only measures levels. Otherwise run `podviz analyze` on the
   finished MP3: it splits voices from music and works out who speaks when.
   Either way it writes per-speaker loudness and frequency levels to a
   `.viz.json` file in the library.
2. **Refine** it in the studio: name speakers, merge duplicates, move
   mislabeled stretches, and mark what you've checked.
3. **Tune** with `podviz tune`. It learns voice profiles from your corrections
   and flags stretches that still look wrong.
4. **Publish** the `.viz.json` next to the audio and render it with the React
   components (`<TrackVisualizer>` cards, or `<RingVisualizer>` with everyone
   on one disc).

## Getting started

### Prerequisites

| Need | For | Notes |
|---|---|---|
| Node.js 22 and npm | studio, React components | Vite 8 needs a current Node LTS |
| Python 3.10+ | analyzer | developed on 3.14 |
| `ffmpeg` on `PATH` | analyzer (decoding any audio format) | `apt install ffmpeg`, `brew install ffmpeg` |
| Hugging Face account and token | `podviz analyze` only (not multitrack) | free; see below |
| A GPU (CUDA or Apple `mps`) | optional, `podviz analyze` only | CPU works; it's just several times slower. Pick one with `--device`. |

### 1. Try the demo (no ML needed, about 2 minutes)

This generates a synthetic two-speaker episode with background music, so you
can see the visualizers and the studio without downloading any models.

```bash
git clone https://github.com/jasonsperske/podcast-visualizer.git && cd podcast-visualizer
python3 -m venv .venv && .venv/bin/pip install -e 'analyzer[dev]'
.venv/bin/python scripts/make_demo.py web/public/demo
cd web && npm install && npm run dev
```

Open <http://localhost:5173> and pick **Synthetic demo**. Use the **Cards / Ring**
toggle to switch visualizers; in Ring view, drag left and right to turn it.

### 2a. Have the multitrack recording? (no ML)

If you recorded each person on their own track (separate mics, a Zoom or
Riverside/SquadCast session, a multitrack export from your DAW), you don't
need the ML models at all. Export one file per track, all starting at the same
moment, and run:

```bash
.venv/bin/podviz multitrack alice.wav bob.wav music.wav \
  --mix episode-12.mp3 -o library/episodes/ep12 --title "Episode 12"
```

- Each file becomes a track named after the file. Files whose names mention
  music, a bed, a theme, room tone and so on are guessed as background; the
  rest are speakers.
- `--mix` is the published episode, which the studio plays. Leave it out and
  the tracks are mixed down to `mix.mp3` instead. Use the published file if
  you can, and make sure it wasn't edited after the multitrack export, or the
  visuals won't line up.
- Each mic also hears the other people a little. A speaker is hidden whenever
  they're more than 20 dB below the loudest speaker (`--bleed-db` to change,
  `0` to turn off), so only real crosstalk lights two people at once.

Then open the episode in the studio, set each track's **Type** (speaker,
background or music) and name the speakers. That's it: skip to step 4.

### 2b. Install the ML models (for finished MP3s)

```bash
.venv/bin/pip install -e 'analyzer[ml]'     # demucs + pyannote + torch (a few GB)
```

The pyannote models are gated. Once, while logged in to huggingface.co:

1. accept the terms on the model pages for
   [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)
   (and [`pyannote/speech-separation-ami-1.0`](https://huggingface.co/pyannote/speech-separation-ami-1.0)
   if you'll use `--speakers separate`);
2. create a read token under *Settings → Access Tokens*, and
   `export HF_TOKEN=hf_...` (or pass `--hf-token`).

Models download on first use and are cached by Hugging Face and torch.

### 3. Analyze your first finished MP3

```bash
.venv/bin/podviz analyze ~/Downloads/episode.mp3 -o library/episodes/ep1 --title "Episode 1"
```

Separation and diarization are the slow parts, and much faster on a GPU than
on CPU. The Demucs result is cached in the episode folder, so re-running is
quicker. The studio lists everything under `library/episodes/`
(set `PODVIZ_LIBRARY` to keep the library elsewhere), so refresh it and pick
the new episode.

### 4. Correct, then tune

In the studio, rename `SPEAKER_00`… (or your track file names) to real names,
set each track's **Type**, merge any speaker that got split in two, and fix
stretches on the timeline. Edits save automatically.
Then:

```bash
.venv/bin/podviz tune
```

From now on, new episodes with the same people come out named, and the
**Check these** panel lists stretches worth a second listen. The sections
below are the detailed reference for each piece.

## Track generator (`analyzer/`)

Full pipeline:

```bash
export HF_TOKEN=...   # accept the pyannote model terms on huggingface.co first
podviz analyze episode.mp3 -o library/episodes/ep42 --title "Episode 42" \
  --diarize-step 0.25 --demucs-overlap 0.1 --save-stems
```

Each output directory is one episode: the `.viz.json`, an `analysis.json`
manifest (source audio, settings, models, voice matches), the raw
`diarization.rttm`, and the Demucs cache. If `library/voices/` has profiles,
speakers are named from them and clusters that match the same person are
merged (`--no-voices` to skip, `--label ID=NAME` to override).

| Stage | Tool | Notes |
|---|---|---|
| Voices vs background | Demucs `htdemucs`, two-stem | `--no-background` skips this for speech-only audio |
| Per-speaker stems | `--speakers diarize` (default) | pyannote `speaker-diarization-community-1`; vocal stem masked by each speaker's turns. Crosstalk lights both speakers. |
| | `--speakers separate` | pyannote `speech-separation-ami-1.0`: real separated waveforms, gated by diarization. Better with heavy overlap, slower. |
| | `--speakers none` | one `voices` track |
| Levels | numpy | RMS + optional log-spaced bands per frame, dB → uint8, shared normalization, noise gate, activity segments |

From a multitrack recording (one file per mic; no ML, see
[Getting started](#2a-have-the-multitrack-recording-no-ml)):

```bash
podviz multitrack host.wav guest.wav bed.wav --mix episode.mp3 -o library/episodes/ep42
```

It writes the same episode folder as `analyze` (track file plus
`analysis.json`, which also lists the source tracks), with 8 bands by default.
`-k ID=KIND` overrides a guessed kind; `--bleed-db` (default 20) sets how far
below the loudest speaker a mic counts as bleed.

If you already have stems from another tool and just want a track file,
outside the library:

```bash
podviz levels -t alice=alice.wav -t bob=bob.wav -t music=bed.wav -k music=music --bands 8 -o ep.viz.json
```

Level options: `--fps` (default 30), `--bands` (default 0 = loudness only),
`--floor-db`, `--gate-db` (zeros separation bleed so a silent speaker sits still).

### Data format (`.viz.json`, v1)

Documented in `analyzer/podviz/format.py`. Each track holds base64 uint8
frames (`frames × channels`, channel 0 = loudness, then bands), plus
`segments`: `[start, end]` spans when that track is active.
Sizes: about 108 KB per track per hour at 30 fps with loudness only, and it
compresses well with gzip or brotli. Lower `--fps` to make it smaller; the
client interpolates between frames.

## Components (`web/src/lib/`)

```tsx
import { SpeakerVisualizer, TrackVisualizer, useActiveTracks } from 'podcast-visualizer';
import 'podcast-visualizer/styles.css'; // optional defaults

const audioRef = useRef<HTMLAudioElement>(null);

<audio ref={audioRef} src="/ep.mp3" controls />
<SpeakerVisualizer audio={audioRef} data="/ep.viz.json">
  <TrackVisualizer track="SPEAKER_00" className="sam" />                 {/* band bars */}
  <TrackVisualizer track="SPEAKER_01" className="riley" variant="wave" /> {/* timeline */}
  <TrackVisualizer track="background" variant="meter" />
</SpeakerVisualizer>
```

Each `<TrackVisualizer>` renders a `div.pv-track` with `data-track`, `data-kind`,
`data-active`, `data-playing` and a `--pv-level` CSS variable (0–1). These
update every animation frame **without React re-renders**, so you can style
each speaker in plain CSS:

```css
.sam { color: teal; }                         /* canvas draws in currentColor */
.sam[data-active='false'] { opacity: .5; }
.sam .avatar { transform: scale(calc(1 + var(--pv-level) * .1)); }
```

- `variant`: `bars` (frequency bands, or a scrolling history when the data has none), `wave` (past and upcoming activity around the playhead), `meter`, `none` (CSS hooks only), or your own `(frame, ctx) => void` draw function.
- `<RingVisualizer>` shows every speaker on one disc, seen from above and slightly behind. The middle rises and ripples with the background track, and each speaker owns an equal arc of the rim, which rises in soft swells shaped by their frequency bands. Props: `rotation` (degrees, where the first speaker's arc is centered; 0 = nearest the viewer), `tilt`, `lift`, `swells` and `swellWidth` (how many rounded swells per speaker and how wide each is), `labels` (names outside the rim), `speakers` / `background` (track ids; default all voices / first non-voice), and `speakerClassName(track, i)`. The disc draws in the root's CSS `color` and each rim in its label's `color`.
- Hooks: `useActiveTracks()` / `useIsActive(id)` re-render only when the speaking state changes. `useTrackFrame(id, fn)` gives a per-frame callback for custom renderers. `useVizData(url)` loads a data file.
- Props on `SpeakerVisualizer`: `smoothing={{attack, release}}` and `offset` (seconds; shifts visuals to compensate for output latency).
- `mergeTracks(data, groups)` renames and/or merges tracks client-side (levels summed as power, segments unioned); `encodeViz(data)` writes the result back to `.viz.json`. Useful when diarization splits one person into two ids.
- `reassignSections(data, [{ from, start, end, to: [...] }])` moves a time range of one track to one or more others (or to nobody, for false positives). Levels and activity segments move with it.
- Visualizers settle to rest while paused, because nothing is audible then.

## Studio and voice profiles

```bash
cd web && npm install && npm run dev      # studio at http://localhost:5173
podviz tune                               # whenever you've made corrections
```

The studio (`web/src/demo/`) opens every episode in `library/episodes/`, served
by a small API in `web/server/library.ts`. You correct the analysis there:

- **Speakers**: rename (suggests existing voice profiles), merge, play a sample,
  and choose whether a speaker's audio trains their profile.
- **Timeline**: select segments or ranges and reassign them to other speakers,
  mark them "not speech", or mark them **reviewed**.
- **Check these**: stretches the last tuning run thinks are mislabeled, with
  one-click fixes.

Edits autosave (with undo/redo and a revision check so two tabs can't overwrite
each other) to `library/episodes/<id>/edits.json`; every revision is also
appended to `edits.log.jsonl`.

`podviz tune` is the manual learning pass. It reads all the edits and:

1. builds a **voice profile** per named speaker (`library/voices/<name>.json`):
   the average pyannote speaker embedding of their solo speech. Only reviewed
   time is used once any is marked. Names the analyzer guessed are never
   trained on until someone marks that time reviewed.
2. calibrates the match threshold between same-voice and different-voice
   similarity (`library/voices/config.json`).
3. suggests a name for every episode's speakers. An episode's own audio is
   never used to name it. Tune also flags windows that don't sound like their
   speaker.
4. exports corrected reference RTTM/UEM plus a pyannote `database.yml` to
   `library/corpus/`, for scoring and future fine-tuning.
5. records which edit revision it processed (`library/tune.json`), so the
   studio shows which episodes have unprocessed edits.

Profiles are rebuilt from scratch on every run, so they always reflect the
current edits. Embeddings are cached per episode, so re-runs are quick.
`podviz voices` lists profiles.

Without the library server (a static build), the studio falls back to the
synthetic example, with edits kept in the browser.

## Development

```bash
.venv/bin/python scripts/make_demo.py web/public/demo   # regenerate the synthetic demo
cd web && npm test && npm run typecheck
npm run build:lib                                       # ESM + .d.ts in web/dist
.venv/bin/pytest analyzer
```

## License

[MIT](LICENSE). The models the analyzer downloads (Demucs, pyannote) have
their own licenses and terms; check them before redistributing their output
or weights.
