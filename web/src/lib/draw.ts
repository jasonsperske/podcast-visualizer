/** Built-in canvas renderers for <TrackVisualizer>. */

import { frameLevel, type VizData } from './format';
import type { TrackFrame } from './engine';

export interface DrawContext {
  ctx: CanvasRenderingContext2D;
  /** Canvas size in device pixels. */
  width: number;
  height: number;
  dpr: number;
  /** Resolved CSS `color` of the visualizer element. */
  color: string;
  data: VizData;
  /** Recent smoothed loudness values, oldest first (for history-style renderers). */
  history: Float32Array;
}

export type DrawFn = (frame: TrackFrame, c: DrawContext) => void;

function roundedBar(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number) {
  const r = Math.min(w / 2, h / 2);
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fill();
}

function centeredBars(c: DrawContext, heights: ArrayLike<number>) {
  const { ctx, width, height, dpr } = c;
  const n = heights.length;
  const gap = Math.max(1, Math.round(2 * dpr));
  const w = Math.max(1, (width - gap * (n - 1)) / n);
  const minH = Math.min(w, 3 * dpr);
  for (let i = 0; i < n; i++) {
    const h = Math.max(minH, heights[i] * height);
    roundedBar(ctx, i * (w + gap), (height - h) / 2, w, h);
  }
}

/** Frequency bands when the data has them, otherwise a scrolling loudness history. */
export const drawBars: DrawFn = (frame, c) => {
  c.ctx.fillStyle = c.color;
  if (c.data.bandCount > 0) {
    // Bands are mapped from a -60 dB floor; ease them so speech fills the box.
    const bands = frame.values.subarray(1);
    const eased = Array.from(bands, (v) => Math.pow(v, 1.6));
    // Mirror low frequencies into the middle: reads like a voice, not an EQ.
    const mirrored = [...eased.slice().reverse(), ...eased];
    centeredBars(c, mirrored);
  } else {
    centeredBars(c, c.history);
  }
};

/** Horizontal loudness meter. */
export const drawMeter: DrawFn = (frame, c) => {
  const { ctx, width, height } = c;
  ctx.fillStyle = c.color;
  ctx.globalAlpha = 0.2;
  roundedBar(ctx, 0, 0, width, height);
  ctx.globalAlpha = 1;
  if (frame.level > 0) roundedBar(ctx, 0, 0, Math.max(height, frame.level * width), height);
};

/**
 * Timeline of the raw level data around the playhead: what was just said on
 * the left, a dimmed preview of the next moment on the right. Useful for
 * seeing turn-taking at a glance.
 */
export function makeWave(windowSeconds = 6, lookahead = 0.25): DrawFn {
  return (frame, c) => {
    const { ctx, width, height, dpr, data } = c;
    const { track, time } = frame;
    const mid = height / 2;
    const playX = width * (1 - lookahead);
    const pxPerSec = width / windowSeconds;
    const step = Math.max(1, Math.round(2 * dpr));

    ctx.fillStyle = c.color;
    for (let x = 0; x < width; x += step) {
      const t = time + (x - playX) / pxPerSec;
      const v = Math.pow(frameLevel(data, track, Math.round(t * data.fps)), 1.5);
      const h = Math.max(dpr, v * height);
      ctx.globalAlpha = x > playX ? 0.3 : 1;
      ctx.fillRect(x, mid - h / 2, step - (step > 1 ? 1 : 0), h);
    }
    ctx.globalAlpha = 0.8;
    ctx.fillRect(Math.round(playX), 0, Math.max(1, dpr), height);
    ctx.globalAlpha = 1;
  };
}

export const drawWave = makeWave();
