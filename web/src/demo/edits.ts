import { mergeTracks, reassignSections, type SectionReassignment, type TrackGroup, type TrackKind, type VizData } from '../lib';

export type Span = [number, number];

export interface TrackEdit {
  label?: string;
  /** What the track is: a speaker (`voice`) or background/music. Overrides the analyzer's guess. */
  kind?: TrackKind;
  mergeInto?: string;
  /** false = don't use this speaker's audio for their voice profile. */
  enroll?: boolean;
}
export type TrackEdits = Record<string, TrackEdit>;

/**
 * Everything the editor records about one episode. The same structure is
 * saved to library/episodes/<id>/edits.json and applied by `podviz tune`
 * (analyzer/podviz/library.py:apply_edits), so keep the two in step.
 */
export interface Edits {
  tracks: TrackEdits;
  /** Applied after merges, in order. Ids are resolved through merges at apply time. */
  sections: SectionReassignment[];
  /** Time ranges someone has listened to and checked. Only these are trusted for training. */
  reviewed: Span[];
}
export const NO_EDITS: Edits = { tracks: {}, sections: [], reviewed: [] };

export const isEmpty = (e: Edits) => !Object.keys(e.tracks).length && !e.sections.length && !e.reviewed.length;

/** Follow merge chains (A -> B -> C) to the final track; cycles fall back to the track itself. */
export function rootOf(id: string, edits: TrackEdits, data: VizData): string {
  const seen = new Set<string>();
  let cur = id;
  while (true) {
    const next = edits[cur]?.mergeInto;
    if (!next || !data.byId.has(next)) return cur;
    if (seen.has(next)) return id;
    seen.add(cur);
    cur = next;
  }
}

/** Turn per-track edits into groups for mergeTracks(), preserving the original order. */
export function editsToGroups(data: VizData, edits: TrackEdits): TrackGroup[] {
  const groups = new Map<string, TrackGroup>();
  for (const t of data.tracks) {
    const root = rootOf(t.id, edits, data);
    let g = groups.get(root);
    if (!g) {
      const label = edits[root]?.label?.trim() || data.byId.get(root)!.label;
      const kind = edits[root]?.kind ?? data.byId.get(root)!.kind;
      groups.set(root, (g = { id: root, label, kind, sources: [] }));
    }
    g.sources.push(t.id);
  }
  return data.tracks.filter((t) => groups.has(t.id)).map((t) => groups.get(t.id)!);
}

/** Original data -> merged/renamed -> sections reassigned. */
export function applyEdits(original: VizData, edits: Edits): VizData {
  const merged = mergeTracks(original, editsToGroups(original, edits.tracks));
  const root = (id: string) => rootOf(id, edits.tracks, original);
  return reassignSections(
    merged,
    edits.sections.map((s) => ({ ...s, from: root(s.from), to: s.to.map(root) })),
  );
}

/** Accepts anything we have ever saved (older saves were just the per-track map). */
export function normalizeEdits(raw: unknown): Edits {
  if (!raw || typeof raw !== 'object') return NO_EDITS;
  const r = raw as Partial<Edits>;
  if (!('tracks' in r) && !('sections' in r) && !('reviewed' in r)) return { ...NO_EDITS, tracks: raw as TrackEdits };
  return { tracks: r.tracks ?? {}, sections: r.sections ?? [], reviewed: r.reviewed ?? [] };
}

// ---------------------------------------------------------------- spans

export function unionSpans(spans: Span[]): Span[] {
  const sorted = spans.filter(([a, b]) => b > a).sort((x, y) => x[0] - y[0]);
  const out: Span[] = [];
  for (const [a, b] of sorted) {
    const last = out[out.length - 1];
    if (last && a <= last[1]) last[1] = Math.max(last[1], b);
    else out.push([a, b]);
  }
  return out;
}

export function subtractSpan(spans: Span[], a: number, b: number): Span[] {
  const out: Span[] = [];
  for (const [s, e] of spans) {
    if (e <= a || s >= b) out.push([s, e]);
    else {
      if (s < a) out.push([s, a]);
      if (e > b) out.push([b, e]);
    }
  }
  return out;
}

export const spanTotal = (spans: Span[]) => spans.reduce((n, [a, b]) => n + b - a, 0);

/** Seconds of [a, b] covered by spans. */
export function covered(spans: Span[], a: number, b: number): number {
  let n = 0;
  for (const [s, e] of spans) n += Math.max(0, Math.min(e, b) - Math.max(s, a));
  return n;
}
