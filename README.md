# Podcast Visualizer

Shows who is talking in a podcast, live, as it plays. Each speaker (and the
background music) gets their own animated visualizer, so a viewer who is deaf
or hard of hearing can follow the conversation: who has the floor, when
someone jumps in, when two people talk over each other, and when the music
comes up.

![The editor playing an episode: Hank is speaking, so Hank's card is lit and its bars move while the other speakers' stay flat. Below, the per-speaker activity lanes and the editable timeline; on the right, the speaker list and suggested corrections.](docs/editor.png)

## Why

Captions tell you *what* was said, but in a conversation with three or four
voices they rarely make it obvious *who* is saying it. Speaker labels in
transcripts lag, get dropped, or need someone to type them by hand. Plain
loudness meters show that *someone* is talking, but not who.

This project separates a recording into one track per speaker plus the
background, so every person gets their own visual that moves only when they
speak. A few choices follow from that goal:

- **The heavy lifting happens once, offline.** Separating voices well needs
  large ML models (Demucs, pyannote). Running them ahead of time means the
  player only reads a small precomputed file (about 100 KB per speaker per
  hour) and syncs it to the audio. It runs on any phone, with no audio
  processing in the browser.
- **The original audio is untouched.** The browser plays your normal MP3; the
  visuals are a separate layer you can drop onto an existing player.
- **Machines get it mostly right; people fix the rest.** Diarization
  confuses similar voices and splits one person into two. The editor makes
  corrections quick, and `podviz tune` learns each person's voice from them,
  so recurring hosts are recognised and named automatically in later episodes.
- **Every speaker is styleable on its own.** The React components expose
  plain CSS hooks (colors, `data-active`, a `--pv-level` variable), so a site
  can give each host their own color, avatar, or animation.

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

1. **Analyze** an episode with `podviz analyze`. It splits voices from music,
   works out who speaks when, and writes per-speaker loudness and frequency
   levels to a `.viz.json` file in the library.
2. **Review** it in the editor: name speakers, merge duplicates, move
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
| Node.js 22 and npm | editor, React components | Vite 8 needs a current Node LTS |
| Python 3.10+ | analyzer | developed on 3.14 |
| `ffmpeg` on `PATH` | analyzer (decoding any audio format) | `apt install ffmpeg`, `brew install ffmpeg` |
| Hugging Face account and token | speaker diarization | free; see below |
| A GPU (CUDA or Apple `mps`) | optional | CPU works; it's just several times slower. Pick one with `--device`. |

### 1. Try the demo (no ML needed, about 2 minutes)

This generates a synthetic two-speaker episode with background music, so you
can see the visualizers and the editor without downloading any models.

```bash
git clone https://github.com/jasonsperske/podcast-visualizer.git && cd podcast-visualizer
python3 -m venv .venv && .venv/bin/pip install -e 'analyzer[dev]'
.venv/bin/python scripts/make_demo.py web/public/demo
cd web && npm install && npm run dev
```

Open <http://localhost:5173> and pick **Synthetic demo**. Use the **Cards / Ring**
toggle to switch visualizers; in Ring view, drag left and right to turn it.

### 2. Install the ML models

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

### 3. Analyze your first episode

```bash
.venv/bin/podviz analyze ~/Downloads/episode.mp3 -o library/episodes/ep1 --title "Episode 1"
```

Separation and diarization are the slow parts, and much faster on a GPU than
on CPU. The Demucs result is cached in the episode folder, so re-running is
quicker. The editor lists everything under `library/episodes/`
(set `PODVIZ_LIBRARY` to keep the library elsewhere), so refresh it and pick
the new episode.

### 4. Correct, then tune

In the editor, rename `SPEAKER_00`… to real names, merge any speaker that got
split in two, and fix stretches on the timeline. Edits save automatically.
Then:

```bash
.venv/bin/podviz tune
```

From now on, new episodes with the same people come out named, and the
**Check these** panel lists stretches worth a second listen. The sections
below are the detailed reference for each piece.

## Analyzer (`analyzer/`)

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

If you already have stems from another tool, skip the ML:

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

## React components (`web/src/lib/`)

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

## Editor and voice profiles

```bash
cd web && npm install && npm run dev      # editor at http://localhost:5173
podviz tune                               # whenever you've made corrections
```

The editor (`web/src/demo/`) opens every episode in `library/episodes/`, served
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
   editor shows which episodes have unprocessed edits.

Profiles are rebuilt from scratch on every run, so they always reflect the
current edits. Embeddings are cached per episode, so re-runs are quick.
`podviz voices` lists profiles.

Without the library server (a static build), the editor falls back to the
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
