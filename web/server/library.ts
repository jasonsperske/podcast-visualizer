/**
 * Library API for the editor, mounted on the Vite dev/preview server.
 *
 *   GET  /api/library                 episodes, voice profiles, last tuning run
 *   GET  /api/episodes/:id            one episode: urls, saved edits, voice matches, review suggestions
 *   GET  /api/episodes/:id/viz        level data
 *   GET  /api/episodes/:id/audio      original audio (supports Range for seeking)
 *   PUT  /api/episodes/:id/edits      save edits: { baseRevision, edits } -> 409 if someone saved since
 *
 * Edits land in library/episodes/<id>/edits.json, every revision is appended
 * to edits.log.jsonl, and `podviz tune` picks them up from there.
 */
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, promises as fs, statSync } from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import path from 'node:path';
import type { Connect, Plugin } from 'vite';

type TrackKind = 'voice' | 'music' | 'background' | 'other';
const TRACK_KINDS: TrackKind[] = ['voice', 'music', 'background', 'other'];

interface Manifest {
  title?: string;
  source?: string;
  audio?: string;
  viz?: string;
  rttm?: string | null;
  voices?: unknown;
  createdAt?: string;
}

export interface SavedEdits {
  format: 'podviz-edits';
  version: 1;
  episode: string;
  revision: number;
  basedOn: string;
  updatedAt: string;
  tracks: Record<string, { label?: string; kind?: TrackKind; mergeInto?: string; enroll?: boolean }>;
  sections: { from: string; start: number; end: number; to: string[] }[];
  reviewed: [number, number][];
}

const ID = /^[\w.-]+$/;
const AUDIO_TYPES: Record<string, string> = { '.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.m4a': 'audio/mp4', '.ogg': 'audio/ogg', '.flac': 'audio/flac' };

async function readJson<T>(p: string): Promise<T | null> {
  try {
    return JSON.parse(await fs.readFile(p, 'utf8')) as T;
  } catch {
    return null;
  }
}

async function writeJsonAtomic(p: string, obj: unknown) {
  const tmp = `${p}.${process.pid}.tmp`;
  await fs.writeFile(tmp, JSON.stringify(obj, null, 2) + '\n');
  await fs.rename(tmp, p);
}

function send(res: ServerResponse, status: number, body: unknown) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json');
  res.setHeader('Cache-Control', 'no-store');
  res.end(JSON.stringify(body));
}

async function body(req: IncomingMessage, limit = 5e6): Promise<unknown> {
  let size = 0;
  const chunks: Buffer[] = [];
  for await (const c of req) {
    size += c.length;
    if (size > limit) throw new Error('body too large');
    chunks.push(c as Buffer);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

const num = (x: unknown) => typeof x === 'number' && Number.isFinite(x);

/** Returns the cleaned edits, or a string describing what's wrong. */
export function validateEdits(raw: unknown): Pick<SavedEdits, 'tracks' | 'sections' | 'reviewed'> | string {
  if (!raw || typeof raw !== 'object') return 'edits must be an object';
  const r = raw as Record<string, unknown>;
  const tracks: SavedEdits['tracks'] = {};
  if (r.tracks != null) {
    if (typeof r.tracks !== 'object') return 'tracks must be an object';
    for (const [id, v] of Object.entries(r.tracks as Record<string, unknown>)) {
      if (!v || typeof v !== 'object') return `tracks.${id} must be an object`;
      const e = v as Record<string, unknown>;
      const out: SavedEdits['tracks'][string] = {};
      if (e.label != null) {
        if (typeof e.label !== 'string' || e.label.length > 200) return `tracks.${id}.label must be a short string`;
        out.label = e.label;
      }
      if (e.kind != null) {
        if (!TRACK_KINDS.includes(e.kind as TrackKind)) return `tracks.${id}.kind must be one of ${TRACK_KINDS.join(', ')}`;
        out.kind = e.kind as TrackKind;
      }
      if (e.mergeInto != null) {
        if (typeof e.mergeInto !== 'string') return `tracks.${id}.mergeInto must be a string`;
        out.mergeInto = e.mergeInto;
      }
      if (e.enroll != null) {
        if (typeof e.enroll !== 'boolean') return `tracks.${id}.enroll must be a boolean`;
        out.enroll = e.enroll;
      }
      tracks[id] = out;
    }
  }
  const sections: SavedEdits['sections'] = [];
  for (const s of (r.sections as unknown[]) ?? []) {
    const x = s as Record<string, unknown>;
    if (!x || typeof x.from !== 'string' || !num(x.start) || !num(x.end) || !Array.isArray(x.to) || !x.to.every((t) => typeof t === 'string'))
      return 'each section needs from, start, end, to[]';
    sections.push({ from: x.from, start: x.start as number, end: x.end as number, to: x.to as string[] });
  }
  const reviewed: SavedEdits['reviewed'] = [];
  for (const s of (r.reviewed as unknown[]) ?? []) {
    if (!Array.isArray(s) || s.length !== 2 || !num(s[0]) || !num(s[1]) || !(s[1] > s[0])) return 'reviewed must be [start, end] pairs';
    reviewed.push([s[0], s[1]]);
  }
  return { tracks, sections, reviewed };
}

export function libraryApi(root: string): Connect.NextHandleFunction {
  const epRoot = path.join(root, 'episodes');
  const shaCache = new Map<string, { mtime: number; sha: string }>();

  async function episode(id: string) {
    if (!ID.test(id)) return null;
    const dir = path.join(epRoot, id);
    if (!existsSync(dir)) return null;
    const manifest = (await readJson<Manifest>(path.join(dir, 'analysis.json'))) ?? {};
    let viz = manifest.viz ? path.join(dir, manifest.viz) : null;
    if (!viz || !existsSync(viz)) {
      const f = (await fs.readdir(dir)).filter((n) => n.endsWith('.viz.json')).sort()[0];
      viz = f ? path.join(dir, f) : null;
    }
    if (!viz) return null;
    const audioRel = manifest.audio ?? manifest.source;
    const audio = audioRel ? path.resolve(dir, audioRel) : null;
    return { id, dir, manifest, viz, audio: audio && existsSync(audio) ? audio : null };
  }

  async function sha(file: string) {
    const mtime = statSync(file).mtimeMs;
    const hit = shaCache.get(file);
    if (hit && hit.mtime === mtime) return hit.sha;
    const s = createHash('sha1').update(await fs.readFile(file)).digest('hex');
    shaCache.set(file, { mtime, sha: s });
    return s;
  }

  async function library() {
    const ids = existsSync(epRoot) ? (await fs.readdir(epRoot, { withFileTypes: true })).filter((d) => d.isDirectory()).map((d) => d.name) : [];
    const tune = await readJson<{ runAt: string; threshold: number; episodes: Record<string, { revision: number }> }>(path.join(root, 'tune.json'));
    const episodes = [];
    for (const id of ids.sort()) {
      const ep = await episode(id);
      if (!ep) continue;
      const edits = await readJson<SavedEdits>(path.join(ep.dir, 'edits.json'));
      const viz = await readJson<{ duration: number }>(ep.viz);
      const tunedRevision = tune?.episodes?.[id]?.revision ?? null;
      episodes.push({
        id,
        title: ep.manifest.title ?? id,
        duration: viz?.duration ?? null,
        createdAt: ep.manifest.createdAt ?? null,
        hasAudio: !!ep.audio,
        revision: edits?.revision ?? 0,
        updatedAt: edits?.updatedAt ?? null,
        tunedRevision,
        pending: !!edits && edits.revision !== (tunedRevision ?? 0),
      });
    }
    const voices = [];
    const vdir = path.join(root, 'voices');
    if (existsSync(vdir)) {
      for (const f of (await fs.readdir(vdir)).filter((n) => n.endsWith('.json')).sort()) {
        const v = await readJson<{ format: string; id: string; name: string; seconds: number; sources: { episode: string; track: string; seconds: number; consistency: number }[] }>(path.join(vdir, f));
        if (v?.format !== 'podviz-voice') continue;
        voices.push({ id: v.id, name: v.name, seconds: v.seconds, sources: v.sources.map(({ episode, track, seconds, consistency }) => ({ episode, track, seconds, consistency })) });
      }
    }
    const config = await readJson<Record<string, unknown>>(path.join(vdir, 'config.json'));
    return { root, episodes, voices, tune: tune ? { runAt: tune.runAt, threshold: tune.threshold } : null, voiceConfig: config };
  }

  function serveFile(req: IncomingMessage, res: ServerResponse, file: string, type: string) {
    const { size } = statSync(file);
    res.setHeader('Content-Type', type);
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Cache-Control', 'no-cache');
    const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '');
    if (m && (m[1] || m[2])) {
      let start = m[1] ? +m[1] : size - +m[2];
      let end = m[1] && m[2] ? +m[2] : size - 1;
      start = Math.max(0, start);
      end = Math.min(end, size - 1);
      if (start > end) {
        res.statusCode = 416;
        res.setHeader('Content-Range', `bytes */${size}`);
        return res.end();
      }
      res.statusCode = 206;
      res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`);
      res.setHeader('Content-Length', end - start + 1);
      return createReadStream(file, { start, end }).pipe(res);
    }
    res.setHeader('Content-Length', size);
    createReadStream(file).pipe(res);
  }

  return async (req, res, next) => {
    const url = new URL(req.url ?? '/', 'http://x');
    if (!url.pathname.startsWith('/api/')) return next();
    try {
      if (url.pathname === '/api/library' && req.method === 'GET') return send(res, 200, await library());

      const m = /^\/api\/episodes\/([^/]+)(?:\/(viz|audio|edits))?$/.exec(url.pathname);
      if (!m) return send(res, 404, { error: 'not found' });
      const ep = await episode(decodeURIComponent(m[1]));
      if (!ep) return send(res, 404, { error: 'no such episode' });
      const part = m[2];
      const editsPath = path.join(ep.dir, 'edits.json');

      if (!part && req.method === 'GET') {
        return send(res, 200, {
          id: ep.id,
          title: ep.manifest.title ?? ep.id,
          dataUrl: `/api/episodes/${ep.id}/viz`,
          audioUrl: ep.audio ? `/api/episodes/${ep.id}/audio` : null,
          basedOn: await sha(ep.viz),
          hasRawTurns: !!ep.manifest.rttm,
          edits: await readJson<SavedEdits>(editsPath),
          voices: ep.manifest.voices ?? null,
          review: await readJson(path.join(ep.dir, 'review.json')),
        });
      }
      if (part === 'viz' && (req.method === 'GET' || req.method === 'HEAD')) return serveFile(req, res, ep.viz, 'application/json');
      if (part === 'audio' && (req.method === 'GET' || req.method === 'HEAD')) {
        if (!ep.audio) return send(res, 404, { error: 'audio not found' });
        return serveFile(req, res, ep.audio, AUDIO_TYPES[path.extname(ep.audio).toLowerCase()] ?? 'application/octet-stream');
      }
      if (part === 'edits' && req.method === 'PUT') {
        const b = (await body(req)) as { baseRevision?: unknown; edits?: unknown };
        const clean = validateEdits(b?.edits);
        if (typeof clean === 'string') return send(res, 400, { error: clean });
        const current = await readJson<SavedEdits>(editsPath);
        const currentRev = current?.revision ?? 0;
        if (b.baseRevision !== currentRev) return send(res, 409, { error: 'conflict', edits: current });
        const saved: SavedEdits = {
          format: 'podviz-edits',
          version: 1,
          episode: ep.id,
          revision: currentRev + 1,
          basedOn: await sha(ep.viz),
          updatedAt: new Date().toISOString(),
          ...clean,
        };
        await writeJsonAtomic(editsPath, saved);
        await fs.appendFile(path.join(ep.dir, 'edits.log.jsonl'), JSON.stringify(saved) + '\n');
        return send(res, 200, saved);
      }
      return send(res, 405, { error: 'method not allowed' });
    } catch (e) {
      return send(res, 500, { error: String(e instanceof Error ? e.message : e) });
    }
  };
}

export function libraryPlugin(root: string): Plugin {
  return {
    name: 'podviz-library',
    configureServer(server) {
      server.middlewares.use(libraryApi(root));
    },
    configurePreviewServer(server) {
      server.middlewares.use(libraryApi(root));
    },
  };
}
