import { useEffect, useRef, type CSSProperties, type HTMLAttributes, type ReactNode } from 'react';
import { drawBars, drawMeter, drawWave, type DrawFn } from './draw';
import type { TrackFrame } from './engine';
import type { VizTrack } from './format';
import { useTrack, useTrackFrame, useVisualizerData } from './SpeakerVisualizer';

export type Variant = 'bars' | 'wave' | 'meter' | 'none';

export interface TrackVisualizerProps extends Omit<HTMLAttributes<HTMLDivElement>, 'children'> {
  /** Track id from the data file, e.g. "SPEAKER_00" or "background". */
  track: string;
  /**
   * Built-in renderer, a custom draw function, or "none" to render only the
   * CSS hooks (`--pv-level`, `data-active`) for pure-CSS visualizers.
   */
  variant?: Variant | DrawFn;
  /** Canvas color. Defaults to the element's CSS `color`, so style it with CSS. */
  color?: string;
  /** Number of history bars when the data has no frequency bands. Default 24. */
  historyLength?: number;
  /** Content rendered after the canvas (labels, avatars...). A function receives the track's metadata. */
  children?: ReactNode | ((track: VizTrack | null) => ReactNode);
}

const VARIANTS: Record<Exclude<Variant, 'none'>, DrawFn> = { bars: drawBars, wave: drawWave, meter: drawMeter };
const HISTORY_INTERVAL = 1 / 20;

/**
 * One speaker's (or the background's) visualizer.
 *
 * Rendered as:
 *   <div class="pv-track {className}" data-track="id" data-kind="voice"
 *        data-active="true|false" data-playing="true|false" style="--pv-level: 0..1">
 *     <canvas class="pv-canvas" />
 *     {children}
 *   </div>
 *
 * The attributes and CSS variable update every frame without re-rendering,
 * so each visualizer can be styled independently with plain CSS.
 */
export function TrackVisualizer({
  track: trackId,
  variant = 'bars',
  color,
  historyLength = 24,
  className,
  style,
  children,
  ...rest
}: TrackVisualizerProps) {
  const rootRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const data = useVisualizerData();
  const track = useTrack(trackId);
  const draw = variant === 'none' ? null : typeof variant === 'function' ? variant : VARIANTS[variant];

  const st = useRef({
    color: '',
    width: 0,
    height: 0,
    dpr: 1,
    active: '',
    playing: '',
    history: new Float32Array(historyLength),
    lastHistoryTime: -Infinity,
    lastFrame: null as TrackFrame | null,
  }).current;

  if (st.history.length !== historyLength) st.history = new Float32Array(historyLength);

  // Track size and color; redraw on change.
  useEffect(() => {
    const root = rootRef.current;
    const canvas = canvasRef.current;
    if (!root || !canvas) return;
    const ro = new ResizeObserver(() => {
      st.dpr = window.devicePixelRatio || 1;
      st.width = Math.round(canvas.clientWidth * st.dpr);
      st.height = Math.round(canvas.clientHeight * st.dpr);
      canvas.width = st.width;
      canvas.height = st.height;
      st.color = color ?? getComputedStyle(root).color;
      if (st.lastFrame) renderRef.current(st.lastFrame);
    });
    ro.observe(canvas);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [color, draw]);

  // A new className or inline style can change the CSS color the canvas draws with.
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    st.color = color ?? getComputedStyle(root).color;
    if (st.lastFrame) renderRef.current(st.lastFrame);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [className, style, color]);

  function render(f: TrackFrame) {
    const root = rootRef.current;
    if (!root) return;
    st.lastFrame = f;

    root.style.setProperty('--pv-level', f.level.toFixed(3));
    const active = String(f.active);
    const playing = String(f.playing);
    if (active !== st.active || playing !== st.playing) {
      st.active = active;
      st.playing = playing;
      root.dataset.active = active;
      root.dataset.playing = playing;
      // CSS may restyle on [data-active]; pick up the new color.
      if (!color) st.color = getComputedStyle(root).color;
    }

    // Push history at a fixed rate regardless of display refresh rate.
    if (Math.abs(f.time - st.lastHistoryTime) >= HISTORY_INTERVAL || !f.playing) {
      st.history.copyWithin(0, 1);
      st.history[st.history.length - 1] = f.level;
      st.lastHistoryTime = f.time;
    }

    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!draw || !ctx || !data || !st.width || !st.height) return;
    ctx.clearRect(0, 0, st.width, st.height);
    draw(f, { ctx, width: st.width, height: st.height, dpr: st.dpr, color: st.color, data, history: st.history });
  }

  const renderRef = useRef(render);
  renderRef.current = render;
  useTrackFrame(trackId, render);

  const label = track?.label ?? trackId;
  return (
    <div
      ref={rootRef}
      className={className ? `pv-track ${className}` : 'pv-track'}
      data-track={trackId}
      data-kind={track?.kind}
      data-active="false"
      data-playing="false"
      role="img"
      aria-label={label}
      style={{ '--pv-level': 0, ...style } as CSSProperties}
      {...rest}
    >
      {draw && <canvas ref={canvasRef} className="pv-canvas" aria-hidden="true" />}
      {typeof children === 'function' ? children(track) : children}
    </div>
  );
}
