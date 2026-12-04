import { describe, expect, it } from 'vitest';
import { decodeViz } from '../lib';
import { applyEdits, covered, normalizeEdits, subtractSpan, unionSpans } from './edits';

const data = decodeViz({
  format: 'podviz',
  version: 1,
  duration: 50,
  fps: 1,
  channels: 1,
  bands: { count: 0, minHz: 0, maxHz: 0 },
  range: { floorDb: -60, ceilDb: 0 },
  encoding: 'u8-base64',
  tracks: [
    { id: 'A', label: 'A', kind: 'voice', segments: [[0, 10], [20, 30]], data: btoa('\x80'.repeat(50)) },
    { id: 'B', label: 'B', kind: 'voice', segments: [[10, 20]], data: btoa('\x80'.repeat(50)) },
    { id: 'C', label: 'C', kind: 'voice', segments: [[40, 45]], data: btoa('\x80'.repeat(50)) },
  ],
});

const segs = (id: string, d = data) => Array.from(d.byId.get(id)!.segments);

describe('applyEdits', () => {
  it('changes what a track is (speaker vs background), also through merges', () => {
    const out = applyEdits(data, { tracks: { C: { kind: 'music' }, B: { mergeInto: 'A' } }, sections: [], reviewed: [] });
    expect(out.byId.get('C')!.kind).toBe('music');
    expect(out.byId.get('A')!.kind).toBe('voice');
    const bg = applyEdits(data, { tracks: { A: { kind: 'background' }, B: { mergeInto: 'A' } }, sections: [], reviewed: [] });
    expect(bg.byId.get('A')!.kind).toBe('background');
  });

  // Same case as analyzer/tests/test_library.py::test_apply_edits_merge_rename_and_sections,
  // so the editor and `podviz tune` agree on what edits mean.
  it('matches the analyzer', () => {
    const out = applyEdits(data, {
      tracks: { C: { mergeInto: 'B' }, B: { label: 'Bea' }, A: { label: 'Al', enroll: false } },
      sections: [
        { from: 'A', start: 22, end: 25, to: ['C'] },
        { from: 'A', start: 28, end: 40, to: [] },
      ],
      reviewed: [],
    });
    expect(out.tracks.map((t) => t.id)).toEqual(['A', 'B']);
    expect(out.byId.get('B')!.label).toBe('Bea');
    expect(segs('B', out)).toEqual([10, 20, 22, 25, 40, 45]);
    expect(segs('A', out)).toEqual([0, 10, 20, 22, 25, 28]);
  });
});

describe('spans', () => {
  it('union, subtract, coverage', () => {
    expect(unionSpans([[5, 8], [0, 2], [1, 3]])).toEqual([[0, 3], [5, 8]]);
    expect(subtractSpan([[0, 10]], 3, 4)).toEqual([[0, 3], [4, 10]]);
    expect(covered([[0, 3], [5, 8]], 2, 6)).toBe(2);
  });
  it('normalizes old saves', () => {
    expect(normalizeEdits({ A: { label: 'x' } })).toEqual({ tracks: { A: { label: 'x' } }, sections: [], reviewed: [] });
  });
});
