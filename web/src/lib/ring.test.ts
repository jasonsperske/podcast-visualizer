import { describe, expect, it } from 'vitest';
import { discLift, rimLift, speakerArcs } from './RingVisualizer';

describe('ring geometry', () => {
  it('gives each speaker an equal share, the first centered on the rotation', () => {
    const arcs = speakerArcs(3, 90);
    expect(arcs[0].center).toBeCloseTo(Math.PI / 2);
    const widths = arcs.map((a) => a.end - a.start);
    expect(widths[1]).toBeCloseTo(widths[0]);
    expect(widths[2]).toBeCloseTo(widths[0]);
    expect(arcs[1].center - arcs[0].center).toBeCloseTo((2 * Math.PI) / 3);
    expect(arcs[0].end).toBeLessThan(arcs[1].start);
  });

  it('a single speaker owns the whole rim', () => {
    const [a] = speakerArcs(1);
    expect(a.end - a.start).toBeCloseTo(2 * Math.PI);
  });

  it('rims rest flat when silent and taper to the arc ends', () => {
    expect(rimLift([0, 0, 0], 2, 0.5)).toBe(0);
    const loud = [1, 1, 0.5];
    expect(Math.max(...Array.from({ length: 41 }, (_, i) => rimLift(loud, 2, i / 40)))).toBeGreaterThan(0.5);
    expect(rimLift(loud, 2, 0)).toBeCloseTo(0);
    expect(rimLift(loud, 2, 1)).toBeCloseTo(0);
  });

  it('the disc is flat at the rim and still when silent', () => {
    expect(discLift([1, 1], 1, 1)).toBeCloseTo(0);
    expect(discLift([0, 0], 1, 0)).toBe(0);
    expect(discLift([1, 0], 1, 0)).toBeGreaterThan(0);
  });

  it('honours the swell count and width', () => {
    const loud = [1, 1, 1];
    const peaks = (swells: number, width: number) => {
      const ys = Array.from({ length: 401 }, (_, i) => rimLift(loud, 2, i / 400, 0, swells, width));
      return ys.filter((y, i) => i > 0 && i < 400 && y > ys[i - 1] && y >= ys[i + 1]).length;
    };
    expect(peaks(5, 0.2)).toBe(5);
    expect(peaks(9, 0.2)).toBe(9);
    expect(peaks(1, 0.3)).toBe(1);
    expect(peaks(5, 1.5)).toBe(1); // wide swells blend into one curve
  });
});
