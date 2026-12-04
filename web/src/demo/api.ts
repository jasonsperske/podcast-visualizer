import { useCallback, useEffect, useState } from 'react';
import type { Edits } from './edits';

/** Shapes served by web/server/library.ts. */
export interface EpisodeSummary {
  id: string;
  title: string;
  duration: number | null;
  createdAt: string | null;
  hasAudio: boolean;
  revision: number;
  updatedAt: string | null;
  tunedRevision: number | null;
  pending: boolean;
}

export interface VoiceSummary {
  id: string;
  name: string;
  seconds: number;
  sources: { episode: string; track: string; seconds: number; consistency: number }[];
}

export interface Library {
  root: string;
  episodes: EpisodeSummary[];
  voices: VoiceSummary[];
  tune: { runAt: string; threshold: number } | null;
  voiceConfig: { threshold: number; calibrated: boolean; separable?: boolean } | null;
}

export interface SavedEdits extends Edits {
  episode: string;
  revision: number;
  basedOn: string;
  updatedAt: string;
}

export interface VoiceMatch {
  match: string | null;
  name: string | null;
  similarity: number;
  candidates: [string, number][];
  windows: number;
  sameAs?: string[];
  applied?: string;
}

export interface ReviewSuggestion {
  track: string;
  start: number;
  end: number;
  similarity: number;
  suggest: string | null;
  suggestSimilarity: number | null;
  reason: string;
}

export interface EpisodeDetail {
  id: string;
  title: string;
  dataUrl: string;
  audioUrl: string | null;
  basedOn: string;
  hasRawTurns: boolean;
  edits: SavedEdits | null;
  voices: {
    matchedAt?: string;
    threshold?: number;
    tracks?: Record<string, VoiceMatch>;
    /** What the last tuning run did with each corrected track. */
    enrolled?: Record<string, { profile: string; name: string; seconds?: number; windows?: number; consistency?: number; skipped?: string }>;
    analysis?: { threshold: number; tracks: Record<string, VoiceMatch> };
  } | null;
  review: { generatedAt: string; revision: number; suggestions: ReviewSuggestion[] } | null;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public body: unknown,
  ) {
    super(`HTTP ${status}`);
  }
}

async function json<T>(r: Response): Promise<T> {
  const type = r.headers.get('content-type') ?? '';
  const body = type.includes('json') ? await r.json() : null;
  if (!r.ok || body === null) throw new ApiError(r.status, body);
  return body as T;
}

export const getLibrary = () => fetch('/api/library').then((r) => json<Library>(r));
export const getEpisode = (id: string) => fetch(`/api/episodes/${encodeURIComponent(id)}`).then((r) => json<EpisodeDetail>(r));
export const putEdits = (id: string, baseRevision: number, edits: Edits) =>
  fetch(`/api/episodes/${encodeURIComponent(id)}/edits`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ baseRevision, edits }),
  }).then((r) => json<SavedEdits>(r));

/** Fetch-on-mount with a reload function. `available` is false when there's no library server (static build). */
export function useLibrary() {
  const [state, setState] = useState<{ library: Library | null; available: boolean | null }>({ library: null, available: null });
  const reload = useCallback(() => {
    getLibrary().then(
      (library) => setState({ library, available: true }),
      () => setState((s) => ({ library: s.library, available: s.library ? true : false })),
    );
  }, []);
  useEffect(() => {
    reload();
    // Pick up `podviz tune` results without a page reload.
    const t = setInterval(reload, 15000);
    const onFocus = () => reload();
    window.addEventListener('focus', onFocus);
    return () => {
      clearInterval(t);
      window.removeEventListener('focus', onFocus);
    };
  }, [reload]);
  return { ...state, reload };
}
