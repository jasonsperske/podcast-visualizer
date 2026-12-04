import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { VisualizerEngine, type TrackFrame } from './engine';
import { decodeViz, encodeViz, isActiveAt, mergeTracks, reassignSections, sampleTrack, type VizJson } from './format';

function b64(bytes: number[]) {
  return Buffer.from(Uint8Array.from(bytes)).toString('base64');
}

function makeJson(): VizJson {
  return {
    format: 'podviz',
    version: 1,
    duration: 0.4,
    fps: 10,
    channels: 2,
    bands: { count: 1, minHz: 80, maxHz: 8000 },
    encoding: 'u8-base64',
    tracks: [
      // frames: [level, band] x 4
      { id: 'a', label: 'Alice', segments: [[0.1, 0.3]], data: b64([0, 0, 255, 100, 255, 200, 0, 0]) },
      { id: 'b', data: b64([0, 0, 0, 0, 0, 0, 0, 0]) },
    ],
  };
}

describe('format', () => {
  it('decodes tracks and metadata', () => {
    const d = decodeViz(makeJson());
    expect(d.tracks.map((t) => t.id)).toEqual(['a', 'b']);
    expect(d.byId.get('a')!.frameCount).toBe(4);
    expect(d.byId.get('a')!.label).toBe('Alice');
    expect(d.byId.get('b')!.label).toBe('b');
    expect(d.bandCount).toBe(1);
  });

  it('interpolates between frames', () => {
    const d = decodeViz(makeJson());
    const out = new Float32Array(2);
    sampleTrack(d, d.byId.get('a')!, 0.05, out);
    expect(out[0]).toBeCloseTo(0.5);
    sampleTrack(d, d.byId.get('a')!, 0.15, out);
    expect(out[0]).toBeCloseTo(1);
    expect(out[1]).toBeCloseTo((100 + 200) / 2 / 255);
    sampleTrack(d, d.byId.get('a')!, 99, out);
    expect(out[0]).toBe(0);
    sampleTrack(d, d.byId.get('a')!, -1, out);
    expect(out[0]).toBe(0);
  });

  it('finds active segments', () => {
    const t = decodeViz(makeJson()).byId.get('a')!;
    expect(isActiveAt(t, 0.05)).toBe(false);
    expect(isActiveAt(t, 0.1)).toBe(true);
    expect(isActiveAt(t, 0.29)).toBe(true);
    expect(isActiveAt(t, 0.3)).toBe(false);
  });

  it('rejects malformed data', () => {
    const j = makeJson();
    j.tracks[0].data = b64([1, 2, 3]);
    expect(() => decodeViz(j)).toThrow(/multiple/);
  });

  it('decodes the generated demo file', () => {
    const json = JSON.parse(readFileSync(resolve(__dirname, '../../public/demo/demo.viz.json'), 'utf8'));
    const d = decodeViz(json);
    expect(d.tracks.length).toBe(3);
    for (const t of d.tracks) expect(t.frameCount).toBeCloseTo(d.duration * d.fps, -1);
  });
});

function fakeAudio(init: Partial<HTMLMediaElement>) {
  const a: Record<string, unknown> = { paused: true, ended: false, seeking: false, readyState: 4, playbackRate: 1, currentTime: 0, ...init };
  return Object.assign(a, { addEventListener() {}, removeEventListener() {} }) as unknown as { -readonly [K in keyof HTMLMediaElement]: HTMLMediaElement[K] };
}

describe('engine', () => {
  it('smooths toward sampled levels while playing and rests when paused', () => {
    const e = new VisualizerEngine({ attack: 0.01, release: 0.05 });
    e.setData(decodeViz(makeJson()));
    const audio = fakeAudio({ paused: false, currentTime: 0.15 });
    e.attach(audio);

    const frames: TrackFrame[] = [];
    e.subscribe('a', (f) => frames.push({ ...f, values: f.values.slice() }));
    const active: string[][] = [];
    e.subscribeActive((s) => active.push([...s]));

    // Hold the media clock at 0.15 s by re-setting it each step (as if seeking).
    for (let i = 1; i <= 10; i++) {
      audio.currentTime = 0.15 + i * 1e-6;
      e.step(i * 16);
    }
    const last = frames.at(-1)!;
    expect(last.level).toBeGreaterThan(0.95);
    expect(last.active).toBe(true);
    expect(active.at(-1)).toEqual(['a']);

    audio.paused = true;
    let more = true;
    for (let i = 11; more && i < 200; i++) more = e.step(i * 16);
    expect(more).toBe(false);
    expect(frames.at(-1)!.level).toBe(0);
    expect(frames.at(-1)!.active).toBe(false);
    expect(active.at(-1)).toEqual([]);
  });

  it('accepts subscriptions before data arrives', () => {
    const e = new VisualizerEngine();
    const seen: string[] = [];
    e.subscribe('a', (f) => seen.push(f.track.id));
    e.setData(decodeViz(makeJson()));
    e.attach(fakeAudio({ paused: false, currentTime: 0.2 }));
    e.step(16);
    expect(seen).toContain('a');
  });
});

describe('mergeTracks', () => {
  it('renames, merges by power sum, and unions segments', () => {
    const j = makeJson();
    j.tracks[1] = { id: 'b', segments: [[0.25, 0.4]], data: b64([0, 0, 255, 100, 0, 0, 255, 0]) };
    const d = decodeViz(j);
    const m = mergeTracks(d, [{ id: 'ab', label: 'Both', sources: ['a', 'b'] }]);
    const t = m.byId.get('ab')!;
    expect(m.tracks.length).toBe(1);
    expect(t.label).toBe('Both');
    // frame 0 silent in both stays exactly 0 (gate preserved)
    expect(t.frames[0]).toBe(0);
    // frame 1: two equal 0 dB sources -> +3 dB, clipped to 255
    expect(t.frames[2]).toBe(255);
    // frame 1 band: 100 + 100 -> +3 dB = 100 + 3/60*255 ≈ 113
    expect(t.frames[3]).toBeGreaterThanOrEqual(112);
    expect(t.frames[3]).toBeLessThanOrEqual(114);
    // frame 3: only b
    expect(t.frames[6]).toBe(255);
    expect(Array.from(t.segments)).toEqual([0.1, 0.4]);
  });

  it('renames a single track without copying its data', () => {
    const d = decodeViz(makeJson());
    const m = mergeTracks(d, [{ id: 'a', label: 'Ann', sources: ['a'] }]);
    expect(m.byId.get('a')!.frames).toBe(d.byId.get('a')!.frames);
    expect(m.byId.get('a')!.label).toBe('Ann');
  });

  it('round-trips through encodeViz', () => {
    const d = decodeViz(makeJson());
    const back = decodeViz(encodeViz(d));
    expect(Array.from(back.byId.get('a')!.frames)).toEqual(Array.from(d.byId.get('a')!.frames));
    expect(Array.from(back.byId.get('a')!.segments)).toEqual([0.1, 0.3]);
  });
});

describe('reassignSections', () => {
  // 'a' active 0.1-0.3, frames 1-2 loud; 'b' silent
  it('moves a section to another track', () => {
    const d = decodeViz(makeJson());
    const r = reassignSections(d, [{ from: 'a', start: 0.2, end: 0.3, to: ['b'] }]);
    const a = r.byId.get('a')!;
    const b = r.byId.get('b')!;
    expect(Array.from(a.frames)).toEqual([0, 0, 255, 100, 0, 0, 0, 0]);
    expect(Array.from(b.frames)).toEqual([0, 0, 0, 0, 255, 200, 0, 0]);
    expect(Array.from(a.segments).map((x) => +x.toFixed(3))).toEqual([0.1, 0.2]);
    expect(Array.from(b.segments).map((x) => +x.toFixed(3))).toEqual([0.2, 0.3]);
    // original untouched
    expect(d.byId.get('a')!.frames[4]).toBe(255);
  });

  it('copies to several targets, or removes with no target', () => {
    const j = makeJson();
    j.tracks.push({ id: 'c', data: b64([0, 0, 0, 0, 0, 0, 0, 0]) });
    const d = decodeViz(j);
    const both = reassignSections(d, [{ from: 'a', start: 0, end: 0.4, to: ['b', 'c'] }]);
    expect(both.byId.get('b')!.frames[2]).toBe(255);
    expect(both.byId.get('c')!.frames[2]).toBe(255);
    expect(both.byId.get('a')!.segments.length).toBe(0);
    const removed = reassignSections(d, [{ from: 'a', start: 0, end: 0.4, to: [] }]);
    expect(Math.max(...removed.byId.get('a')!.frames)).toBe(0);
    expect(Math.max(...removed.byId.get('b')!.frames)).toBe(0);
  });

  it('splits a segment when reassigning its middle', () => {
    const d = decodeViz(makeJson());
    const r = reassignSections(d, [{ from: 'a', start: 0.15, end: 0.25, to: ['b'] }]);
    expect(Array.from(r.byId.get('a')!.segments).map((x) => +x.toFixed(3))).toEqual([0.1, 0.15, 0.25, 0.3]);
  });
});
