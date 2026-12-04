import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { DEFAULT_SWELLS, DEFAULT_SWELL_WIDTH, RingVisualizer, SpeakerVisualizer, TrackVisualizer, useActiveTracks, useVisualizerData, useVizData } from '../lib';
import { getEpisode, useLibrary, type EpisodeDetail, type Library } from './api';
import { colorClass } from './colors';
import { applyEdits, spanTotal } from './edits';
import { LearningPanel, openSuggestions, ReviewPanel } from './LearningPanels';
import { SectionEditor } from './SectionEditor';
import { SpeakerEditor } from './SpeakerEditor';
import { useEpisodeEdits, type EditsStore, type EpisodeEdits } from './useEpisodeEdits';
import '../lib/styles.css';
import './demo.css';

interface StaticEpisode {
  id: string;
  title: string;
  dataUrl: string;
  audioUrl: string;
}

const DEMO: StaticEpisode = { id: 'demo', title: 'Synthetic demo', dataUrl: '/demo/demo.viz.json', audioUrl: '/demo/demo.mp3' };

export function App() {
  const { library, available, reload } = useLibrary();
  const [choice, setChoice] = useState(() => decodeURIComponent(location.hash.slice(1)));
  const [local, setLocal] = useState<StaticEpisode | null>(null);

  const libIds = library?.episodes.map((e) => e.id) ?? [];
  const ids = [...libIds, DEMO.id, ...(local ? [local.id] : [])];
  const selected = ids.includes(choice) ? choice : (libIds[0] ?? (available === false ? DEMO.id : null));

  useEffect(() => {
    if (selected && location.hash.slice(1) !== encodeURIComponent(selected)) history.replaceState(null, '', `#${encodeURIComponent(selected)}`);
  }, [selected]);

  const picker = (
    <label className="episode">
      <span className="sr-only">Episode</span>
      <select value={selected ?? ''} onChange={(e) => setChoice(e.target.value)}>
        {library && library.episodes.length > 0 && (
          <optgroup label="Library">
            {library.episodes.map((ep) => (
              <option key={ep.id} value={ep.id}>
                {ep.title}
                {ep.pending ? ' •' : ''}
              </option>
            ))}
          </optgroup>
        )}
        <optgroup label="Examples">
          <option value={DEMO.id}>{DEMO.title}</option>
          {local && <option value={local.id}>{local.title}</option>}
        </optgroup>
      </select>
    </label>
  );

  const onLoadOwn = useCallback((ep: StaticEpisode) => {
    setLocal(ep);
    setChoice(ep.id);
  }, []);
  const loadOwn = <LoadYourOwn onLoad={onLoadOwn} />;

  if (!selected) return <main className="app loading">Loading library…</main>;
  if (library && libIds.includes(selected)) {
    return <LibraryEpisode key={selected} id={selected} library={library} reloadLibrary={reload} picker={picker} footer={loadOwn} />;
  }
  const ep = selected === local?.id ? local : DEMO;
  return (
    <Workspace
      key={ep.id}
      title={ep.title}
      dataUrl={ep.dataUrl}
      audioUrl={ep.audioUrl}
      store={{ kind: 'browser', key: `podviz-edits:${ep.id === DEMO.id ? DEMO.dataUrl : `local:${ep.title}`}` }}
      picker={picker}
      footer={loadOwn}
      notice={
        available === false ? 'No library server: edits are kept in this browser only. Run the editor with `npm run dev` to save them for tuning.' : undefined
      }
    />
  );
}

/** Loads an episode's details (and refreshes them after each tuning run). */
function LibraryEpisode({ id, library, reloadLibrary, picker, footer }: { id: string; library: Library; reloadLibrary: () => void; picker: ReactNode; footer: ReactNode }) {
  const [detail, setDetail] = useState<EpisodeDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const tunedAt = library.tune?.runAt;
  useEffect(() => {
    getEpisode(id).then(setDetail, (e) => setError(String(e)));
  }, [id, tunedAt]);
  if (error) return <main className="app">Couldn't load {id}: {error}</main>;
  if (!detail) return <main className="app loading">Loading {id}…</main>;
  const stale = detail.edits && detail.edits.basedOn && detail.edits.basedOn !== detail.basedOn;
  return (
    <Workspace
      title={detail.title}
      dataUrl={detail.dataUrl}
      audioUrl={detail.audioUrl ?? ''}
      store={{ kind: 'library', episode: id, saved: detail.edits, legacyKey: `podviz-edits:/episodes/${id}.viz.json` }}
      detail={detail}
      library={library}
      onSaved={reloadLibrary}
      picker={picker}
      footer={footer}
      notice={
        stale
          ? 'This episode was re-analyzed after these edits were made, so speaker ids may no longer line up. Check them before tuning.'
          : !detail.audioUrl
            ? "The original audio file wasn't found (see analysis.json)."
            : undefined
      }
    />
  );
}

interface WorkspaceProps {
  title: string;
  dataUrl: string;
  audioUrl: string;
  store: EditsStore;
  detail?: EpisodeDetail;
  library?: Library;
  onSaved?: () => void;
  picker: ReactNode;
  footer: ReactNode;
  notice?: string;
}

function Workspace({ title, dataUrl, audioUrl, store, detail, library, onSaved, picker, footer, notice }: WorkspaceProps) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [view, setView] = useState<'cards' | 'ring'>(() => (localStorage.getItem('podviz-view') === 'ring' ? 'ring' : 'cards'));
  useEffect(() => localStorage.setItem('podviz-view', view), [view]);
  const { data: original, error } = useVizData(dataUrl);
  const h = useEpisodeEdits(store);
  const { edits, set } = h;
  const data = useMemo(() => original && applyEdits(original, edits), [original, edits]);
  const suggestions = useMemo(() => (original && detail ? openSuggestions(detail.review, original, edits) : []), [detail, original, edits]);

  useEffect(() => {
    if (h.revision) onSaved?.();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [h.revision]);

  const play = (time: number) => {
    const a = audioRef.current;
    if (!a) return;
    a.currentTime = time;
    void a.play();
  };

  return (
    <main className="app">
      <header className="topbar">
        <h1>Who's talking?</h1>
        {picker}
        <SaveStatus h={h} />
        <div className="history">
          <button type="button" onClick={h.undo} disabled={!h.canUndo} title="Undo (Ctrl+Z)">
            ↶ Undo
          </button>
          <button type="button" onClick={h.redo} disabled={!h.canRedo} title="Redo (Ctrl+Shift+Z)">
            ↷ Redo
          </button>
        </div>
      </header>

      {notice && <p className="notice">{notice}</p>}
      {error ? <p role="alert">Couldn't load {title}: {String(error)}</p> : null}

      <div className="workspace">
        <div className="main-col">
          <section className="panel player" aria-label="Player">
            <audio ref={audioRef} src={audioUrl || undefined} controls preload="auto" />
            <div className="view-toggle" role="radiogroup" aria-label="Visualizer">
              {(['cards', 'ring'] as const).map((v) => (
                <button key={v} type="button" role="radio" aria-checked={view === v} className={view === v ? 'primary' : ''} onClick={() => setView(v)}>
                  {v === 'cards' ? 'Cards' : 'Ring'}
                </button>
              ))}
            </div>
            <SpeakerVisualizer audio={audioRef} data={data}>
              <NowSpeaking />
              {view === 'cards' ? <Speakers /> : <Ring />}
              <Timeline />
            </SpeakerVisualizer>
          </section>
          {data && (
            <SectionEditor
              data={data}
              audio={audioRef}
              sections={edits.sections}
              onSectionsChange={(sections) => set({ ...edits, sections })}
              reviewed={edits.reviewed}
              onReviewedChange={(reviewed) => set({ ...edits, reviewed })}
              suggestions={suggestions}
            />
          )}
        </div>
        <aside className="side-col">
          {original && data && (
            <SpeakerEditor
              data={original}
              edited={data}
              edits={edits}
              onChange={set}
              onPreview={play}
              fileName={`${title.replace(/[^\w.-]+/g, '_')}.viz.json`}
              voices={library?.voices ?? []}
              matches={detail?.voices?.tracks}
              applied={detail?.voices?.analysis?.tracks}
              enrolled={detail?.voices?.enrolled}
              reviewedSeconds={spanTotal(edits.reviewed)}
            />
          )}
          {detail && data && (
            <ReviewPanel
              suggestions={suggestions}
              generatedAt={detail.review?.generatedAt ?? null}
              data={data}
              edits={edits}
              onChange={set}
              onPlay={play}
            />
          )}
          {library && detail && <LearningPanel library={library} current={detail.id} />}
          {footer}
        </aside>
      </div>
    </main>
  );
}

function SaveStatus({ h }: { h: EpisodeEdits }) {
  switch (h.status) {
    case 'browser':
      return <span className="save-status">Saved in this browser</span>;
    case 'saved':
      return <span className="save-status ok">{h.revision ? `Saved · rev ${h.revision}` : 'No edits yet'}</span>;
    case 'unsaved':
    case 'saving':
      return <span className="save-status busy">Saving…</span>;
    case 'error':
      return (
        <span className="save-status bad" role="alert">
          Couldn't save ({h.error}){' '}
          <button type="button" onClick={h.retry}>
            Retry
          </button>
        </span>
      );
    case 'conflict':
      return (
        <span className="save-status bad" role="alert">
          Saved from another tab meanwhile.{' '}
          <button type="button" onClick={() => h.resolve('theirs')}>
            Load theirs
          </button>{' '}
          <button type="button" onClick={() => h.resolve('mine')}>
            Keep mine
          </button>
        </span>
      );
  }
}

function NowSpeaking() {
  const active = useActiveTracks();
  const data = useVisualizerData();
  const voices = data?.tracks.filter((t) => t.kind === 'voice' && active.has(t.id)) ?? [];
  return (
    <p className="now-speaking" aria-live="polite">
      {voices.length ? voices.map((t) => t.label).join(' & ') : ' '}
    </p>
  );
}

/** One card per voice track, plus a slim meter for everything else. */
function Speakers() {
  const data = useVisualizerData();
  if (!data) return <p>Loading…</p>;
  const voices = data.tracks.filter((t) => t.kind === 'voice');
  const others = data.tracks.filter((t) => t.kind !== 'voice');
  return (
    <>
      <section className="speakers">
        {voices.map((t, i) => (
          <TrackVisualizer key={t.id} track={t.id} className={`speaker speaker-${i % 4}`}>
            <div className="avatar">{t.label.slice(0, 1)}</div>
            <span className="name">{t.label}</span>
          </TrackVisualizer>
        ))}
      </section>
      {others.map((t) => (
        <TrackVisualizer key={t.id} track={t.id} variant="meter" className="ambient">
          <span className="name">{t.label}</span>
        </TrackVisualizer>
      ))}
    </>
  );
}

/** All speakers on one disc. Drag left/right (or use arrow keys) to turn it. */
function Ring() {
  const data = useVisualizerData();
  const [rotation, setRotation] = useState(0);
  const [tilt, setTilt] = useState(28);
  const [swells, setSwells] = useState(DEFAULT_SWELLS);
  const [swellWidth, setSwellWidth] = useState(DEFAULT_SWELL_WIDTH);
  const [labels, setLabels] = useState(true);
  const drag = useRef<{ x: number; rotation: number } | null>(null);
  if (!data) return <p>Loading…</p>;
  const deg = ((Math.round(rotation) % 360) + 360) % 360;
  return (
    <section className="ring-demo">
      <RingVisualizer
        className="ring"
        rotation={rotation}
        tilt={tilt}
        swells={swells}
        swellWidth={swellWidth}
        labels={labels}
        speakerClassName={(t) => colorClass(data.tracks, t)}
        tabIndex={0}
        title="Drag left or right to turn"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, rotation };
        }}
        onPointerMove={(e) => {
          if (drag.current) setRotation(drag.current.rotation + (e.clientX - drag.current.x) * 0.5);
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        onKeyDown={(e) => {
          if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
            e.preventDefault();
            setRotation((r) => r + (e.key === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 45 : 5));
          }
        }}
      />
      <div className="ring-controls">
        <span>Rotation {deg}°</span>
        <label>
          Tilt <input type="range" min={10} max={80} value={tilt} onChange={(e) => setTilt(Number(e.target.value))} /> {tilt}°
        </label>
        <label>
          Swells <input type="range" min={1} max={16} value={swells} onChange={(e) => setSwells(Number(e.target.value))} /> {swells}
        </label>
        <label>
          Swell width{' '}
          <input type="range" min={0.1} max={1.5} step={0.02} value={swellWidth} onChange={(e) => setSwellWidth(Number(e.target.value))} />{' '}
          {swellWidth.toFixed(2)}
        </label>
        <label>
          <input type="checkbox" checked={labels} onChange={(e) => setLabels(e.target.checked)} /> Names
        </label>
      </div>
    </section>
  );
}

function Timeline() {
  const data = useVisualizerData();
  if (!data) return null;
  return (
    <section className="timeline" aria-label="Recent activity">
      {data.tracks.map((t) => (
        <TrackVisualizer key={t.id} track={t.id} variant="wave" className={`lane ${colorClass(data.tracks, t)}`}>
          <span className="name">{t.label}</span>
        </TrackVisualizer>
      ))}
    </section>
  );
}

function LoadYourOwn({ onLoad }: { onLoad: (s: StaticEpisode) => void }) {
  const [audio, setAudio] = useState<File | null>(null);
  const [data, setData] = useState<File | null>(null);
  useEffect(() => {
    if (!audio || !data) return;
    const s = { id: `local:${audio.name}`, title: audio.name, audioUrl: URL.createObjectURL(audio), dataUrl: URL.createObjectURL(data) };
    onLoad(s);
    return () => {
      URL.revokeObjectURL(s.audioUrl);
      URL.revokeObjectURL(s.dataUrl);
    };
  }, [audio, data, onLoad]);
  return (
    <details className="panel load">
      <summary>Open a file outside the library</summary>
      <p className="hint">Edits to files opened here stay in this browser. To tune from them, analyze into the library instead.</p>
      <label>
        Audio <input type="file" accept="audio/*" onChange={(e) => setAudio(e.target.files?.[0] ?? null)} />
      </label>
      <label>
        .viz.json <input type="file" accept=".json,application/json" onChange={(e) => setData(e.target.files?.[0] ?? null)} />
      </label>
    </details>
  );
}
