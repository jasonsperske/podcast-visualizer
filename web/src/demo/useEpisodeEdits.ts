import { useCallback, useEffect, useReducer, useRef } from 'react';
import { ApiError, putEdits, type SavedEdits } from './api';
import { isEmpty, NO_EDITS, normalizeEdits, type Edits } from './edits';

export type SaveStatus = 'saved' | 'unsaved' | 'saving' | 'error' | 'conflict' | 'browser';

/**
 * Where an episode's edits live: the library server (shared with `podviz
 * tune`) or, without one, this browser's localStorage.
 */
export type EditsStore =
  | { kind: 'library'; episode: string; saved: SavedEdits | null; legacyKey?: string }
  | { kind: 'browser'; key: string };

interface State {
  edits: Edits;
  past: Edits[];
  future: Edits[];
  /** Coalesce rapid edits of the same kind (typing a name) into one undo step. */
  lastKey: string | null;
  lastAt: number;
  revision: number;
  status: SaveStatus;
  /** Bumped on every change; a save only counts as "saved" if nothing changed meanwhile. */
  version: number;
  error: string | null;
  theirs: SavedEdits | null;
}

type Action =
  | { type: 'set'; edits: Edits; key?: string }
  | { type: 'undo' }
  | { type: 'redo' }
  | { type: 'saving' }
  | { type: 'saved'; saved: SavedEdits; version: number }
  | { type: 'error'; error: string }
  | { type: 'conflict'; theirs: SavedEdits | null }
  | { type: 'resolve'; take: 'theirs' | 'mine' }
  | { type: 'retry' };

const HISTORY = 200;
const COALESCE_MS = 1200;

function reducer(s: State, a: Action): State {
  const dirty = (x: Partial<State>): State => ({
    ...s,
    ...x,
    version: s.version + 1,
    status: s.status === 'browser' ? 'browser' : s.status === 'conflict' ? 'conflict' : 'unsaved',
  });
  switch (a.type) {
    case 'set': {
      if (a.edits === s.edits) return s;
      const now = Date.now();
      const coalesce = a.key != null && a.key === s.lastKey && now - s.lastAt < COALESCE_MS;
      return dirty({
        edits: a.edits,
        past: coalesce ? s.past : [...s.past, s.edits].slice(-HISTORY),
        future: [],
        lastKey: a.key ?? null,
        lastAt: now,
      });
    }
    case 'undo':
      if (!s.past.length) return s;
      return dirty({ edits: s.past[s.past.length - 1], past: s.past.slice(0, -1), future: [s.edits, ...s.future], lastKey: null });
    case 'redo':
      if (!s.future.length) return s;
      return dirty({ edits: s.future[0], past: [...s.past, s.edits], future: s.future.slice(1), lastKey: null });
    case 'retry':
      return dirty({});
    case 'saving':
      return { ...s, status: 'saving', error: null };
    case 'saved':
      return { ...s, revision: a.saved.revision, status: a.version === s.version ? 'saved' : 'unsaved', error: null };
    case 'error':
      return { ...s, status: 'error', error: a.error };
    case 'conflict':
      return { ...s, status: 'conflict', theirs: a.theirs };
    case 'resolve': {
      const rev = s.theirs?.revision ?? 0;
      if (a.take === 'theirs') {
        return { ...s, edits: normalizeEdits(s.theirs), past: [...s.past, s.edits], future: [], revision: rev, status: 'saved', theirs: null, version: s.version + 1 };
      }
      return { ...s, revision: rev, status: 'unsaved', theirs: null, version: s.version + 1 };
    }
  }
}

function readBrowser(key: string): Edits | null {
  try {
    const raw = localStorage.getItem(key);
    return raw ? normalizeEdits(JSON.parse(raw)) : null;
  } catch {
    return null;
  }
}

function init(store: EditsStore): State {
  const base = { past: [], future: [], lastKey: null, lastAt: 0, version: 0, error: null, theirs: null };
  if (store.kind === 'browser') {
    return { ...base, edits: readBrowser(store.key) ?? NO_EDITS, revision: 0, status: 'browser' };
  }
  if (store.saved) return { ...base, edits: normalizeEdits(store.saved), revision: store.saved.revision, status: 'saved' };
  // First open of an episode edited before the library existed: bring the old browser edits along.
  const legacy = store.legacyKey ? readBrowser(store.legacyKey) : null;
  if (legacy && !isEmpty(legacy)) return { ...base, edits: legacy, revision: 0, status: 'unsaved', version: 1 };
  return { ...base, edits: NO_EDITS, revision: 0, status: 'saved' };
}

/**
 * Edits for one episode with undo/redo and autosave. Mount it with a `key`
 * per episode so switching episodes starts fresh.
 */
export function useEpisodeEdits(store: EditsStore) {
  const [s, dispatch] = useReducer(reducer, store, init);
  const inflight = useRef(false);

  // Autosave, debounced.
  useEffect(() => {
    if (s.status === 'browser') {
      const key = (store as { key: string }).key;
      if (isEmpty(s.edits)) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify(s.edits));
      return;
    }
    if (s.status !== 'unsaved' || store.kind !== 'library') return;
    const t = setTimeout(async () => {
      if (inflight.current) return;
      inflight.current = true;
      const version = s.version;
      dispatch({ type: 'saving' });
      try {
        const saved = await putEdits(store.episode, s.revision, s.edits);
        dispatch({ type: 'saved', saved, version });
        if (store.legacyKey) localStorage.removeItem(store.legacyKey);
      } catch (e) {
        if (e instanceof ApiError && e.status === 409) dispatch({ type: 'conflict', theirs: (e.body as { edits: SavedEdits | null }).edits });
        else dispatch({ type: 'error', error: e instanceof ApiError ? String((e.body as { error?: string })?.error ?? e.message) : String(e) });
      } finally {
        inflight.current = false;
      }
    }, 600);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
    // revision: re-check after each save lands, in case edits arrived while it was in flight.
  }, [s.version, s.status, s.revision]);

  // Don't lose unsaved work on close.
  useEffect(() => {
    if (s.status !== 'unsaved' && s.status !== 'saving' && s.status !== 'error' && s.status !== 'conflict') return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [s.status]);

  // Undo/redo keys, leaving text fields their own undo.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return;
      const el = e.target as HTMLElement;
      if (el.closest('input, textarea, [contenteditable="true"]')) return;
      const k = e.key.toLowerCase();
      if (k === 'z' && !e.shiftKey) dispatch({ type: 'undo' });
      else if ((k === 'z' && e.shiftKey) || k === 'y') dispatch({ type: 'redo' });
      else return;
      e.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const set = useCallback((edits: Edits, key?: string) => dispatch({ type: 'set', edits, key }), []);
  return {
    edits: s.edits,
    set,
    undo: () => dispatch({ type: 'undo' }),
    redo: () => dispatch({ type: 'redo' }),
    canUndo: s.past.length > 0,
    canRedo: s.future.length > 0,
    status: s.status,
    revision: s.revision,
    error: s.error,
    retry: () => dispatch({ type: 'retry' }),
    resolve: (take: 'theirs' | 'mine') => dispatch({ type: 'resolve', take }),
  };
}

export type EpisodeEdits = ReturnType<typeof useEpisodeEdits>;
