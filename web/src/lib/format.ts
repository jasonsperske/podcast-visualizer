/** Decoding for the `.viz.json` files written by the podviz analyzer. */

export type TrackKind = 'voice' | 'music' | 'background' | 'other';

export interface VizTrackJson {
  id: string;
  label?: string;
  kind?: TrackKind;
  segments?: [number, number][];
  data: string;
}

export interface VizJson {
  format: 'podviz';
  version: number;
  duration: number;
  fps: number;
  channels: number;
  bands?: { count: number; minHz: number; maxHz: number };
  range?: { floorDb: number; ceilDb: number };
  encoding: 'u8-base64';
  tracks: VizTrackJson[];
}

export interface VizTrack {
  id: string;
  label: string;
  kind: TrackKind;
  /** Frame-major bytes: frames[f * channels + c]. Channel 0 is loudness, 1.. are bands. */
  frames: Uint8Array;
  frameCount: number;
  /** Flattened [start0, end0, start1, end1, ...] in seconds, sorted. */
  segments: Float64Array;
}

export interface VizData {
  duration: number;
  fps: number;
  channels: number;
  bandCount: number;
  bands: { count: number; minHz: number; maxHz: number };
  /** dB range that byte values 0..255 map onto. */
  range: { floorDb: number; ceilDb: number };
  tracks: VizTrack[];
  byId: Map<string, VizTrack>;
}

function base64ToBytes(b64: string): Uint8Array {
  const native = (Uint8Array as unknown as { fromBase64?: (s: string) => Uint8Array }).fromBase64;
  if (native) return native(b64);
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function decodeViz(json: VizJson): VizData {
  if (json.format !== 'podviz') throw new Error('not a podviz file');
  if (json.version !== 1) throw new Error(`unsupported podviz version ${json.version}`);
  if (json.encoding !== 'u8-base64') throw new Error(`unsupported encoding ${json.encoding}`);

  const channels = json.channels;
  const tracks: VizTrack[] = json.tracks.map((t) => {
    const frames = base64ToBytes(t.data);
    if (frames.length % channels !== 0) {
      throw new Error(`track ${t.id}: ${frames.length} bytes is not a multiple of ${channels} channels`);
    }
    const segs = (t.segments ?? []).slice().sort((a, b) => a[0] - b[0]);
    return {
      id: t.id,
      label: t.label ?? t.id,
      kind: t.kind ?? 'voice',
      frames,
      frameCount: frames.length / channels,
      segments: Float64Array.from(segs.flat()),
    };
  });

  return {
    duration: json.duration,
    fps: json.fps,
    channels,
    bandCount: json.bands?.count ?? channels - 1,
    bands: json.bands ?? { count: channels - 1, minHz: 80, maxHz: 8000 },
    range: json.range ?? { floorDb: -60, ceilDb: 0 },
    tracks,
    byId: new Map(tracks.map((t) => [t.id, t])),
  };
}

export async function loadViz(url: string, init?: RequestInit): Promise<VizData> {
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`failed to load ${url}: ${res.status}`);
  return decodeViz((await res.json()) as VizJson);
}

/**
 * Sample every channel of a track at `time` (seconds), linearly interpolated
 * between frames, into `out` as 0..1 values. Frame f is centred on f / fps.
 */
export function sampleTrack(data: VizData, track: VizTrack, time: number, out: Float32Array): Float32Array {
  const { channels, fps } = data;
  const pos = time * fps;
  if (!(pos >= 0) || track.frameCount === 0) {
    out.fill(0);
    return out;
  }
  const f0 = Math.min(Math.floor(pos), track.frameCount - 1);
  const f1 = Math.min(f0 + 1, track.frameCount - 1);
  const k = pos >= track.frameCount - 1 ? 0 : pos - f0;
  const a = f0 * channels;
  const b = f1 * channels;
  const n = Math.min(out.length, channels);
  for (let c = 0; c < n; c++) {
    out[c] = (track.frames[a + c] * (1 - k) + track.frames[b + c] * k) / 255;
  }
  return out;
}

/** Loudness (channel 0) of a single frame index, 0..1. Out-of-range frames are 0. */
export function frameLevel(data: VizData, track: VizTrack, frame: number): number {
  if (frame < 0 || frame >= track.frameCount) return 0;
  return track.frames[frame * data.channels] / 255;
}

/** Whether `time` falls inside one of the track's activity segments (binary search). */
export function isActiveAt(track: VizTrack, time: number): boolean {
  const s = track.segments;
  let lo = 0;
  let hi = s.length / 2 - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (time < s[mid * 2]) hi = mid - 1;
    else if (time >= s[mid * 2 + 1]) lo = mid + 1;
    else return true;
  }
  return false;
}

export interface TrackGroup {
  /** Id of the resulting track. */
  id: string;
  /** Display label; defaults to the first source's label. */
  label?: string;
  kind?: TrackKind;
  /** Ids of the tracks to combine. Unknown ids are ignored. */
  sources: string[];
}

/**
 * Rename and/or merge tracks. Each group becomes one output track, in group
 * order. Merged levels are summed as acoustic power (not averaged), so two
 * speakers mixed together read like their combined loudness; activity
 * segments are unioned.
 */
export function mergeTracks(data: VizData, groups: TrackGroup[]): VizData {
  const { power, toByte } = powerScale(data);
  const tracks: VizTrack[] = [];
  for (const g of groups) {
    const srcs = g.sources.map((id) => data.byId.get(id)).filter((t): t is VizTrack => !!t);
    if (!srcs.length) continue;
    const first = srcs[0];
    let frames = first.frames;
    let frameCount = first.frameCount;
    let segments = first.segments;
    if (srcs.length > 1) {
      frameCount = Math.max(...srcs.map((t) => t.frameCount));
      const n = frameCount * data.channels;
      const acc = new Float64Array(n);
      for (const t of srcs) for (let i = 0; i < t.frames.length; i++) acc[i] += power[t.frames[i]];
      frames = new Uint8Array(n);
      for (let i = 0; i < n; i++) frames[i] = toByte(acc[i]);
      segments = unionSegments(srcs.map((t) => t.segments));
    }
    tracks.push({ id: g.id, label: g.label ?? first.label, kind: g.kind ?? first.kind, frames, frameCount, segments });
  }
  return { ...data, tracks, byId: new Map(tracks.map((t) => [t.id, t])) };
}

/** byte <-> linear power for this file's dB range. Byte 0 stays silent (it's the analyzer's noise gate). */
function powerScale(data: VizData) {
  const { floorDb, ceilDb } = data.range;
  const span = ceilDb - floorDb;
  const power = new Float64Array(256);
  for (let v = 1; v < 256; v++) power[v] = Math.pow(10, (floorDb + (v / 255) * span) / 10);
  const toByte = (p: number) =>
    p <= 0 ? 0 : Math.max(1, Math.min(255, Math.round(((10 * Math.log10(p) - floorDb) / span) * 255)));
  return { power, toByte };
}

export interface SectionReassignment {
  /** Track the section currently belongs to. */
  from: string;
  /** Seconds. */
  start: number;
  end: number;
  /** Tracks that should get it. Several = they all speak it (e.g. talking in unison). Empty = not speech: just remove it. */
  to: string[];
}

/**
 * Move time ranges of one track's activity to other track(s), applied in
 * order. Levels in the range are added (as power) to each target and cleared
 * from the source; activity segments inside the range move with them.
 */
export function reassignSections(data: VizData, sections: SectionReassignment[]): VizData {
  if (!sections.length) return data;
  const { power, toByte } = powerScale(data);
  const C = data.channels;
  const tracks = data.tracks.map((t) => ({ ...t }));
  const byId = new Map(tracks.map((t) => [t.id, t]));
  const owned = new Set<string>();
  const own = (t: VizTrack) => {
    if (!owned.has(t.id)) {
      t.frames = t.frames.slice();
      owned.add(t.id);
    }
  };

  for (const s of sections) {
    const src = byId.get(s.from);
    if (!src || !(s.end > s.start)) continue;
    const targets = [...new Set(s.to)].filter((id) => id !== s.from).map((id) => byId.get(id)).filter((t): t is VizTrack => !!t);
    const f0 = Math.max(0, Math.round(s.start * data.fps));
    const f1 = Math.min(src.frameCount, Math.round(s.end * data.fps));
    own(src);
    targets.forEach(own);
    for (let i = f0 * C; i < f1 * C; i++) {
      const v = src.frames[i];
      if (!v) continue;
      for (const t of targets) if (i < t.frames.length) t.frames[i] = toByte(power[t.frames[i]] + power[v]);
      src.frames[i] = 0;
    }
    const moved = clipSegments(src.segments, s.start, s.end);
    src.segments = subtractRange(src.segments, s.start, s.end);
    for (const t of targets) t.segments = unionSegments([t.segments, moved]);
  }
  return { ...data, tracks, byId };
}

function clipSegments(s: Float64Array, a: number, b: number): Float64Array {
  const out: number[] = [];
  for (let i = 0; i < s.length; i += 2) {
    const lo = Math.max(s[i], a);
    const hi = Math.min(s[i + 1], b);
    if (hi > lo) out.push(lo, hi);
  }
  return Float64Array.from(out);
}

function subtractRange(s: Float64Array, a: number, b: number): Float64Array {
  const out: number[] = [];
  for (let i = 0; i < s.length; i += 2) {
    const [lo, hi] = [s[i], s[i + 1]];
    if (hi <= a || lo >= b) out.push(lo, hi);
    else {
      if (lo < a) out.push(lo, a);
      if (hi > b) out.push(b, hi);
    }
  }
  return Float64Array.from(out);
}

function unionSegments(lists: Float64Array[]): Float64Array {
  const spans: [number, number][] = [];
  for (const s of lists) for (let i = 0; i < s.length; i += 2) spans.push([s[i], s[i + 1]]);
  spans.sort((a, b) => a[0] - b[0]);
  const out: number[] = [];
  for (const [a, b] of spans) {
    const n = out.length;
    if (n && a <= out[n - 1]) out[n - 1] = Math.max(out[n - 1], b);
    else out.push(a, b);
  }
  return Float64Array.from(out);
}

function bytesToBase64(bytes: Uint8Array): string {
  const native = (bytes as unknown as { toBase64?: () => string }).toBase64;
  if (native) return native.call(bytes);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

/** Serialize back to the `.viz.json` format (e.g. to save renamed/merged speakers). */
export function encodeViz(data: VizData): VizJson {
  return {
    format: 'podviz',
    version: 1,
    duration: data.duration,
    fps: data.fps,
    channels: data.channels,
    bands: data.bands,
    range: data.range,
    encoding: 'u8-base64',
    tracks: data.tracks.map((t) => {
      const segments: [number, number][] = [];
      for (let i = 0; i < t.segments.length; i += 2) segments.push([t.segments[i], t.segments[i + 1]]);
      return { id: t.id, label: t.label, kind: t.kind, segments, data: bytesToBase64(t.frames) };
    }),
  };
}
