// @vitest-environment node
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { libraryApi, validateEdits } from './library';

let root: string;
let server: Server;
let base: string;

beforeAll(async () => {
  root = mkdtempSync(path.join(tmpdir(), 'podviz-lib-'));
  const ep = path.join(root, 'episodes', 'ep1');
  mkdirSync(ep, { recursive: true });
  writeFileSync(path.join(ep, 'ep1.viz.json'), JSON.stringify({ duration: 12, tracks: [] }));
  writeFileSync(path.join(ep, 'ep1.mp3'), Buffer.alloc(1000, 7));
  writeFileSync(path.join(ep, 'analysis.json'), JSON.stringify({ title: 'Episode one', viz: 'ep1.viz.json', audio: 'ep1.mp3' }));
  const api = libraryApi(root);
  server = createServer((req, res) => api(req as never, res, () => ((res.statusCode = 404), res.end())));
  await new Promise<void>((r) => server.listen(0, r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(() => server.close());

const put = (baseRevision: number, edits: unknown) =>
  fetch(`${base}/api/episodes/ep1/edits`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ baseRevision, edits }) });

describe('library api', () => {
  it('lists episodes', async () => {
    const lib = await (await fetch(`${base}/api/library`)).json();
    expect(lib.episodes).toEqual([expect.objectContaining({ id: 'ep1', title: 'Episode one', duration: 12, hasAudio: true, revision: 0, pending: false })]);
  });

  it('saves revisions, logs them, and rejects stale writes', async () => {
    const edits = { tracks: { S0: { label: 'Alice' } }, sections: [], reviewed: [[0, 5]] };
    const r1 = await put(0, edits);
    expect(r1.status).toBe(200);
    expect((await r1.json()).revision).toBe(1);
    const r2 = await put(1, { ...edits, tracks: { S0: { label: 'Alicia' } } });
    expect((await r2.json()).revision).toBe(2);

    const stale = await put(1, edits);
    expect(stale.status).toBe(409);
    expect((await stale.json()).edits.tracks.S0.label).toBe('Alicia');

    const log = readFileSync(path.join(root, 'episodes', 'ep1', 'edits.log.jsonl'), 'utf8').trim().split('\n');
    expect(log.map((l) => JSON.parse(l).revision)).toEqual([1, 2]);
    const detail = await (await fetch(`${base}/api/episodes/ep1`)).json();
    expect(detail.edits.revision).toBe(2);
    expect(detail.edits.basedOn).toBe(detail.basedOn);
    const lib = await (await fetch(`${base}/api/library`)).json();
    expect(lib.episodes[0].pending).toBe(true);
  });

  it('rejects malformed edits and bad ids', async () => {
    expect((await put(2, { reviewed: [[5, 1]] })).status).toBe(400);
    expect((await fetch(`${base}/api/episodes/..%2Fx`)).status).toBe(404);
  });

  it('serves audio ranges', async () => {
    const r = await fetch(`${base}/api/episodes/ep1/audio`, { headers: { Range: 'bytes=10-19' } });
    expect(r.status).toBe(206);
    expect(r.headers.get('content-range')).toBe('bytes 10-19/1000');
    expect((await r.arrayBuffer()).byteLength).toBe(10);
  });
});

describe('validateEdits', () => {
  it('keeps known fields only', () => {
    expect(validateEdits({ tracks: { A: { label: 'x', junk: 1 } } })).toEqual({ tracks: { A: { label: 'x' } }, sections: [], reviewed: [] });
    expect(typeof validateEdits({ sections: [{ from: 'A' }] })).toBe('string');
    expect(validateEdits({ tracks: { M: { kind: 'background' } } })).toEqual({ tracks: { M: { kind: 'background' } }, sections: [], reviewed: [] });
    expect(typeof validateEdits({ tracks: { M: { kind: 'robot' } } })).toBe('string');
  });
});
