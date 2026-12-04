import { useEffect, useRef, useState, type CSSProperties, type HTMLAttributes } from 'react';
import type { TrackFrame } from './engine';
import type { VizTrack } from './format';
import { useVisualizerData, useVisualizerEngine } from './SpeakerVisualizer';

export interface RingVisualizerProps extends Omit<HTMLAttributes<HTMLDivElement>, 'children'> {
  /** Voice tracks around the rim, in order. Default: every `voice` track in the data. */
  speakers?: string[];
  /** Track that flexes the middle of the disc. Default: the first non-voice track; `null` for none. */
  background?: string | null;
  /** Degrees: where the first speaker's arc is centered. 0 = nearest the viewer; increases counterclockwise seen from above. */
  rotation?: number;
  /** Camera elevation above the ground, in degrees. Default 28. */
  tilt?: number;
  /** Tallest lift of a speaker's rim, as a fraction of the disc radius. Default 0.45. */
  lift?: number;
  /** Rounded swells along each speaker's arc (when the data has frequency bands). Default 7. */
  swells?: number;
  /** Width of one swell, in swells: small values give distinct bumps, large ones blend into a single curve. Default 0.32. */
  swellWidth?: number;
  /** Show each speaker's name outside the rim. Default false. */
  labels?: boolean;
  /** Extra class for a speaker's label. Its CSS `color` is also the color of that speaker's rim. */
  speakerClassName?: (track: VizTrack, index: number) => string | undefined;
}

/** Arc of the rim owned by each speaker, in radians: equal shares, the first centered on `rotationDeg`. */
export function speakerArcs(count: number, rotationDeg = 0, gap = 0.06): { start: number; end: number; center: number }[] {
  const share = (Math.PI * 2) / Math.max(1, count);
  const g = count > 1 ? Math.min(gap, share * 0.1) : 0;
  const rot = (rotationDeg * Math.PI) / 180;
  return Array.from({ length: count }, (_, i) => {
    const center = rot + i * share;
    return { start: center - share / 2 + g, end: center + share / 2 - g, center };
  });
}

/**
 * Height of a speaker's rim at `u` (0..1 along its arc), 0..1. Tapers to 0 at
 * both ends. With frequency bands the rim is a row of soft rounded swells,
 * lows in the middle of the arc and highs toward the ends, blending into one
 * flowing curve.
 */
export function rimLift(
  values: ArrayLike<number>,
  bandCount: number,
  u: number,
  time = 0,
  swells = DEFAULT_SWELLS,
  swellWidth = DEFAULT_SWELL_WIDTH,
): number {
  u = Math.min(1, Math.max(0, u));
  const env = Math.pow(Math.sin(Math.PI * u), 0.8);
  const level = values[0] ?? 0;
  if (bandCount > 0) {
    // A few broad swells read better than one per band: resample the bands
    // onto `swells` points, mirrored so the lowest band is the middle swell.
    const n = Math.max(1, Math.round(swells));
    const w = Math.max(0.05, swellWidth);
    const half = (n - 1) / 2;
    const reach = Math.ceil(w * 3) + 1;
    const x = u * n - 0.5; // 0 = centre of the first swell
    let sum = 0;
    for (let c = Math.max(0, Math.floor(x) - reach); c <= Math.min(n - 1, Math.ceil(x) + reach); c++) {
      const pos = half > 0 ? (Math.abs(c - half) / half) * (bandCount - 1) : 0;
      const i = Math.floor(pos);
      const lo = values[1 + i] ?? 0;
      const hi = values[1 + Math.min(bandCount - 1, i + 1)] ?? 0;
      const band = lo + (hi - lo) * (pos - i);
      const d = x - c;
      sum += Math.pow(band, 1.5) * Math.exp(-(d * d) / (2 * w * w));
    }
    return env * Math.min(1, 0.2 * level + 0.95 * sum);
  }
  return env * level * (0.8 + 0.2 * Math.sin(u * Math.PI * 3 - time * 4));
}

/** Default swells along each speaker's arc, and the Gaussian width of one, in swells. */
export const DEFAULT_SWELLS = 7;
export const DEFAULT_SWELL_WIDTH = 0.32;

/** Height of the background surface at radius `r` (0 = center, 1 = rim). Zero at the rim. */
export function discLift(values: ArrayLike<number>, bandCount: number, r: number, time = 0): number {
  const level = values[0] ?? 0;
  let y = level * 0.6;
  if (bandCount > 0) {
    for (let k = 0; k < bandCount; k++) y += (0.35 / Math.sqrt(bandCount)) * values[1 + k] * Math.cos(r * Math.PI * (k + 1.5) - time * (2 + k * 0.7));
  } else {
    y += 0.3 * level * Math.cos(r * Math.PI * 3 - time * 3);
  }
  return y * (1 - r * r);
}

const ARC_SAMPLES = 160;
const DISC_LINES = 11;
const DISC_SAMPLES = 40;
const LABEL_RADIUS = 1.22;
const CAMERA_DISTANCE = 5;

/**
 * Every speaker on one disc, seen from above and slightly behind. The middle
 * of the disc rises and ripples with the background track; each speaker owns
 * an equal arc of the rim, which lifts with their voice.
 *
 * Rendered as:
 *   <div class="pv-ring" data-playing="true|false" style="color: (disc color)">
 *     <canvas class="pv-canvas" />
 *     <div class="pv-ring-label {speakerClassName}" data-track="id"
 *          data-active="true|false" style="--pv-level: 0..1">Name</div> ...
 *   </div>
 *
 * The disc draws in the root's CSS `color`; each rim draws in its label's
 * `color`, so style speakers with `speakerClassName`. Labels exist (hidden)
 * even when `labels` is false, so they can carry the colors.
 */
export function RingVisualizer({
  speakers,
  background,
  rotation = 0,
  tilt = 28,
  lift = 0.45,
  swells = DEFAULT_SWELLS,
  swellWidth = DEFAULT_SWELL_WIDTH,
  labels = false,
  speakerClassName,
  className,
  style,
  ...rest
}: RingVisualizerProps) {
  const engine = useVisualizerEngine();
  const data = useVisualizerData();
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const labelRefs = useRef(new Map<string, HTMLDivElement>()).current;

  const voiceTracks = speakers
    ? speakers.map((id) => data?.byId.get(id)).filter((t): t is VizTrack => !!t)
    : (data?.tracks.filter((t) => t.kind === 'voice') ?? []);
  const bgId = background === undefined ? (data?.tracks.find((t) => t.kind !== 'voice')?.id ?? null) : background;
  const classes = voiceTracks.map((t, i) => speakerClassName?.(t, i) ?? '');
  const ids = voiceTracks.map((t) => t.id);
  const idsKey = ids.join('\n');

  const [st] = useState(() => ({
    width: 0,
    height: 0,
    dpr: 1,
    frames: new Map<string, TrackFrame>(),
    colors: new Map<string, string>(),
    discColor: '',
    active: new Map<string, string>(),
    playing: '',
    scheduled: false,
  }));

  const props = { ids, bgId, rotation, tilt, lift, swells, swellWidth, labels, data };
  const propsRef = useRef(props);
  propsRef.current = props;

  function readColors() {
    const root = rootRef.current;
    if (!root) return;
    st.discColor = getComputedStyle(root).color;
    for (const [id, el] of labelRefs) st.colors.set(id, getComputedStyle(el).color);
  }

  function render() {
    st.scheduled = false;
    const { ids, bgId, rotation, tilt, lift, swells, swellWidth, labels, data } = propsRef.current;
    const root = rootRef.current;
    const ctx = canvasRef.current?.getContext('2d');
    if (!root || !ctx || !data || !st.width || !st.height) return;

    // CSS hooks, written without re-rendering.
    let recolor = false;
    for (const id of ids) {
      const f = st.frames.get(id);
      const el = labelRefs.get(id);
      if (!f || !el) continue;
      el.style.setProperty('--pv-level', f.level.toFixed(3));
      const active = String(f.active);
      if (st.active.get(id) !== active) {
        st.active.set(id, active);
        el.dataset.active = active;
        recolor = true;
      }
    }
    const anyFrame = st.frames.values().next().value as TrackFrame | undefined;
    const playing = String(!!anyFrame?.playing);
    if (playing !== st.playing) {
      st.playing = playing;
      root.dataset.playing = playing;
      recolor = true;
    }
    if (recolor || !st.discColor) readColors();

    const { width: W, height: H, dpr } = st;
    const e = (Math.min(85, Math.max(5, tilt)) * Math.PI) / 180;
    const se = Math.sin(e);
    const ce = Math.cos(e);
    const unit = (x: number, y: number, z: number): [number, number] => {
      const p = CAMERA_DISTANCE / (CAMERA_DISTANCE - (y * se + z * ce));
      return [x * p, (z * se - y * ce) * p];
    };
    // Fit the scene's projected bounds (labels, raised rim, raised middle) to the canvas.
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    const extend = ([x, y]: [number, number]) => {
      minX = Math.min(minX, x); maxX = Math.max(maxX, x);
      minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    };
    for (let s = 0; s < 48; s++) {
      const a = (s / 48) * Math.PI * 2;
      const lr = labels ? LABEL_RADIUS : 1;
      extend(unit(Math.sin(a) * lr, 0, Math.cos(a) * lr));
      extend(unit(Math.sin(a), lift, Math.cos(a)));
    }
    extend(unit(0, lift * 0.7, 0));
    const padX = (labels ? 56 : 8) * dpr;
    const padY = (labels ? 16 : 8) * dpr;
    const R = Math.max(1, Math.min((W - 2 * padX) / (maxX - minX), (H - 2 * padY) / (maxY - minY)));
    const cx = W / 2 - ((minX + maxX) / 2) * R;
    const cy = H / 2 - ((minY + maxY) / 2) * R;
    const project = (x: number, y: number, z: number): [number, number] => {
      const [ux, uy] = unit(x, y, z);
      return [cx + ux * R, cy + uy * R];
    };

    ctx.clearRect(0, 0, W, H);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    // Rim ribbons, split into the half behind the disc and the half in front.
    const time = anyFrame?.time ?? 0;
    const arcs = speakerArcs(ids.length, rotation);
    type Run = { id: string; top: [number, number][]; ground: [number, number][]; active: boolean };
    const back: Run[] = [];
    const front: Run[] = [];
    arcs.forEach((arc, i) => {
      const id = ids[i];
      const f = st.frames.get(id);
      let run: Run | null = null;
      let wasFront: boolean | null = null;
      for (let s = 0; s <= ARC_SAMPLES; s++) {
        const u = s / ARC_SAMPLES;
        const a = arc.start + (arc.end - arc.start) * u;
        const x = Math.sin(a);
        const z = Math.cos(a);
        const y = f ? rimLift(f.values, data.bandCount, u, time, swells, swellWidth) * lift : 0;
        const pt = project(x, y, z);
        const gr = project(x, 0, z);
        const isFront = z >= 0;
        if (isFront !== wasFront) {
          if (run) {
            run.top.push(pt);
            run.ground.push(gr);
          }
          run = { id, top: [], ground: [], active: !!f?.active };
          (isFront ? front : back).push(run);
          wasFront = isFront;
        }
        run!.top.push(pt);
        run!.ground.push(gr);
      }
    });

    const drawRun = (r: Run) => {
      const color = st.colors.get(r.id) || st.discColor;
      ctx.fillStyle = color;
      ctx.strokeStyle = color;
      ctx.globalAlpha = r.active ? 0.22 : 0.1;
      ctx.beginPath();
      r.top.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      for (let k = r.ground.length - 1; k >= 0; k--) ctx.lineTo(r.ground[k][0], r.ground[k][1]);
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = r.active ? 1 : 0.6;
      ctx.lineWidth = 3 * dpr;
      ctx.beginPath();
      r.top.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
      ctx.globalAlpha = 1;
    };

    back.forEach(drawRun);

    // The disc: ground outline, then lines across it, back to front.
    const bg = bgId ? st.frames.get(bgId) : undefined;
    ctx.strokeStyle = st.discColor;
    ctx.fillStyle = st.discColor;
    ctx.globalAlpha = 0.07;
    ctx.beginPath();
    for (let s = 0; s <= 96; s++) {
      const a = (s / 96) * Math.PI * 2;
      const [x, y] = project(Math.sin(a), 0, Math.cos(a));
      if (s) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    }
    ctx.fill();
    ctx.globalAlpha = 0.35;
    ctx.lineWidth = 1 * dpr;
    ctx.stroke();

    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 1.75 * dpr;
    const discScale = lift * 0.7;
    for (let k = 0; k < DISC_LINES; k++) {
      const z = -0.92 + (1.84 * (k + 0.5)) / DISC_LINES;
      const half = Math.sqrt(1 - z * z) * 0.97;
      ctx.beginPath();
      for (let s = 0; s <= DISC_SAMPLES; s++) {
        const x = -half + (2 * half * s) / DISC_SAMPLES;
        const r = Math.min(1, Math.hypot(x, z));
        const y = bg ? discLift(bg.values, data.bandCount, r, time) * discScale : 0;
        const [px, py] = project(x, y, z);
        if (s) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    front.forEach(drawRun);

    // Labels sit on the ground just outside the middle of each arc.
    arcs.forEach((arc, i) => {
      const el = labelRefs.get(ids[i]);
      if (!el) return;
      const [x, y] = project(Math.sin(arc.center) * LABEL_RADIUS, 0, Math.cos(arc.center) * LABEL_RADIUS);
      el.style.transform = `translate(${(x / dpr).toFixed(1)}px, ${(y / dpr).toFixed(1)}px) translate(-50%, -50%)`;
    });
  }

  const renderRef = useRef(render);
  renderRef.current = render;
  const schedule = () => {
    if (st.scheduled) return;
    st.scheduled = true;
    queueMicrotask(() => renderRef.current());
  };

  // One listener per drawn track; the engine calls them all in one step, so
  // a microtask draws once with every track's latest frame.
  useEffect(() => {
    const all = bgId ? [...ids, bgId] : ids;
    st.frames.clear();
    const offs = all.map((id) =>
      engine.subscribe(id, (f) => {
        st.frames.set(id, f);
        schedule();
      }),
    );
    return () => offs.forEach((off) => off());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engine, idsKey, bgId, data]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver(() => {
      st.dpr = window.devicePixelRatio || 1;
      st.width = Math.round(canvas.clientWidth * st.dpr);
      st.height = Math.round(canvas.clientHeight * st.dpr);
      canvas.width = st.width;
      canvas.height = st.height;
      readColors();
      schedule();
    });
    ro.observe(canvas);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Geometry or styling props changed: redraw, even while paused.
  const classKey = classes.join('\n');
  useEffect(() => {
    readColors();
    schedule();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rotation, tilt, lift, swells, swellWidth, labels, className, style, classKey, idsKey, bgId]);

  const names = voiceTracks.map((t) => t.label).join(', ');
  return (
    <div
      ref={rootRef}
      className={className ? `pv-ring ${className}` : 'pv-ring'}
      data-playing="false"
      role="img"
      aria-label={names ? `Speakers: ${names}` : 'Speakers'}
      style={style as CSSProperties}
      {...rest}
    >
      <canvas ref={canvasRef} className="pv-canvas" aria-hidden="true" />
      {voiceTracks.map((t, i) => (
        <div
          key={t.id}
          ref={(el) => {
            if (el) labelRefs.set(t.id, el);
            else labelRefs.delete(t.id);
          }}
          className={classes[i] ? `pv-ring-label ${classes[i]}` : 'pv-ring-label'}
          data-track={t.id}
          data-active="false"
          hidden={!labels}
          aria-hidden="true"
        >
          {t.label}
        </div>
      ))}
    </div>
  );
}
