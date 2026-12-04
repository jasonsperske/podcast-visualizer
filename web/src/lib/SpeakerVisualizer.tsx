import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useState,
  useSyncExternalStore,
  type ReactNode,
  type RefObject,
} from 'react';
import { VisualizerEngine, type SmoothingOptions, type TrackListener } from './engine';
import { loadViz, type VizData, type VizTrack } from './format';

const EngineContext = createContext<VisualizerEngine | null>(null);
const DataContext = createContext<VizData | null>(null);

export interface SpeakerVisualizerProps {
  /** The <audio> (or <video>) element playing the original mix, or a ref to it. */
  audio: RefObject<HTMLMediaElement | null> | HTMLMediaElement | null;
  /** Decoded data, or a URL to a `.viz.json` file. */
  data: VizData | string | null;
  /** Envelope smoothing applied on the client. */
  smoothing?: SmoothingOptions;
  /** Seconds added to the audio clock (positive = visuals lead). Default 0. */
  offset?: number;
  onError?: (err: unknown) => void;
  children?: ReactNode;
}

/**
 * Syncs visualizer data to a media element and provides it to the
 * `<TrackVisualizer>` children (or any component using the hooks).
 * Renders no DOM of its own, so lay the children out however you like.
 */
export function SpeakerVisualizer({ audio, data, smoothing, offset = 0, onError, children }: SpeakerVisualizerProps) {
  const [engine] = useState(() => new VisualizerEngine(smoothing));
  const resolved = useVizData(typeof data === 'string' ? data : null, onError);
  const vizData = typeof data === 'string' ? resolved.data : data;

  useEffect(() => {
    engine.setSmoothing(smoothing ?? {});
  }, [engine, smoothing?.attack, smoothing?.release]);

  useEffect(() => {
    engine.offset = offset;
  }, [engine, offset]);

  useEffect(() => {
    engine.setData(vizData);
  }, [engine, vizData]);

  // Layout effect so the element is attached before first paint. attach() is
  // a no-op when the element hasn't changed, so running it every render is cheap
  // and picks up refs that were populated after mount.
  useLayoutEffect(() => {
    engine.attach(audio && 'current' in audio ? audio.current : audio);
  });
  useEffect(() => () => engine.detach(), [engine]);

  return (
    <EngineContext.Provider value={engine}>
      <DataContext.Provider value={vizData}>{children}</DataContext.Provider>
    </EngineContext.Provider>
  );
}

export function useVisualizerEngine(): VisualizerEngine {
  const e = useContext(EngineContext);
  if (!e) throw new Error('must be used inside <SpeakerVisualizer>');
  return e;
}

/** The decoded data from the nearest <SpeakerVisualizer>, or null while loading. */
export function useVisualizerData(): VizData | null {
  return useContext(DataContext);
}

/** Metadata (label, kind, segments) for one track. */
export function useTrack(trackId: string): VizTrack | null {
  return useVisualizerData()?.byId.get(trackId) ?? null;
}

/**
 * Call `fn` every animation frame with the track's smoothed levels. Does not
 * re-render: write to a ref, canvas or style inside the callback.
 */
export function useTrackFrame(trackId: string, fn: TrackListener) {
  const engine = useVisualizerEngine();
  const ref = useLatest(fn);
  useEffect(() => engine.subscribe(trackId, (f) => ref.current(f)), [engine, trackId, ref]);
}

/** Ids of tracks currently inside a speaking segment. Re-renders only when the set changes. */
export function useActiveTracks(): ReadonlySet<string> {
  const engine = useVisualizerEngine();
  return useSyncExternalStore(
    (cb) => engine.subscribeActive(cb),
    () => engine.getActive(),
    () => engine.getActive(),
  );
}

/** Whether one track is currently active. Re-renders only when it flips. */
export function useIsActive(trackId: string): boolean {
  const engine = useVisualizerEngine();
  return useSyncExternalStore(
    (cb) => engine.subscribeActive(cb),
    () => engine.getActive().has(trackId),
    () => false,
  );
}

/** Fetch and decode a `.viz.json` file. */
export function useVizData(url: string | null, onError?: (err: unknown) => void) {
  const [state, setState] = useState<{ url: string | null; data: VizData | null; error: unknown }>({
    url: null,
    data: null,
    error: null,
  });
  const errRef = useLatest(onError);
  useEffect(() => {
    if (!url) return;
    const ctl = new AbortController();
    loadViz(url, { signal: ctl.signal }).then(
      (data) => setState({ url, data, error: null }),
      (error) => {
        if (ctl.signal.aborted) return;
        setState({ url, data: null, error });
        errRef.current?.(error);
      },
    );
    return () => ctl.abort();
  }, [url, errRef]);
  const current = state.url === url;
  return {
    data: current ? state.data : null,
    error: current ? state.error : null,
    loading: !!url && !current,
  };
}

function useLatest<T>(value: T) {
  const [ref] = useState(() => ({ current: value }));
  ref.current = value;
  return ref;
}
