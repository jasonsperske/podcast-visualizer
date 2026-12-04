/**
 * Playback engine: follows an <audio> element's clock and turns the static
 * level data into smoothed per-track frames once per animation frame.
 *
 * Subscribers are called outside React's render cycle, so visualizers can
 * update a canvas or CSS variable at 60 fps without re-rendering anything.
 */

import { isActiveAt, sampleTrack, type VizData, type VizTrack } from './format';

export interface TrackFrame {
  track: VizTrack;
  /** Playback time in seconds that this frame represents. */
  time: number;
  /** Smoothed loudness, 0..1. */
  level: number;
  /** Smoothed channel values (index 0 = loudness, 1.. = bands), 0..1. Reused between calls: copy if you keep it. */
  values: Float32Array;
  /** Inside one of the analyzer's speaking/activity segments. False while paused. */
  active: boolean;
  /** Whether audio is currently playing. */
  playing: boolean;
}

export type TrackListener = (frame: TrackFrame) => void;
export type ActiveListener = (active: ReadonlySet<string>) => void;

export interface SmoothingOptions {
  /** Seconds to rise ~63% toward a louder value. Default 0.03. */
  attack?: number;
  /** Seconds to fall ~63% toward a quieter value. Default 0.18. */
  release?: number;
}

interface TrackState {
  frame: TrackFrame;
  raw: Float32Array;
}

/** Largest gap (s) we'll extrapolate across when currentTime hasn't advanced. */
const MAX_EXTRAPOLATE = 0.25;
const SETTLED = 1e-3;

export class VisualizerEngine {
  private audio: HTMLMediaElement | null = null;
  private data: VizData | null = null;
  private states = new Map<string, TrackState>();
  private listeners = new Map<string, Set<TrackListener>>();
  private activeListeners = new Set<ActiveListener>();
  private active = new Set<string>();
  private raf = 0;
  private lastNow = 0;
  private lastMediaTime = -1;
  private lastMediaNow = 0;
  private attack: number;
  private release: number;

  /** Seconds added to the media clock, e.g. to compensate output latency. */
  offset = 0;

  constructor(smoothing: SmoothingOptions = {}) {
    this.attack = smoothing.attack ?? 0.03;
    this.release = smoothing.release ?? 0.18;
  }

  setSmoothing(s: SmoothingOptions) {
    this.attack = s.attack ?? this.attack;
    this.release = s.release ?? this.release;
  }

  setData(data: VizData | null) {
    this.data = data;
    this.states = new Map();
    for (const track of data?.tracks ?? []) {
      this.states.set(track.id, {
        raw: new Float32Array(data!.channels),
        frame: { track, time: 0, level: 0, values: new Float32Array(data!.channels), active: false, playing: false },
      });
    }
    this.active = new Set();
    for (const fn of this.activeListeners) fn(this.active);
    this.kick();
  }

  getData() {
    return this.data;
  }

  attach(audio: HTMLMediaElement | null) {
    if (audio === this.audio) return;
    this.detach();
    this.audio = audio;
    if (!audio) return;
    for (const ev of EVENTS) audio.addEventListener(ev, this.kick);
    this.kick();
  }

  detach() {
    if (this.audio) for (const ev of EVENTS) this.audio.removeEventListener(ev, this.kick);
    this.audio = null;
    cancelAnimationFrame(this.raf);
    this.raf = 0;
  }

  /** Listen to a track's frames. Safe to call before data loads or for ids not in the data. */
  subscribe(trackId: string, fn: TrackListener): () => void {
    let set = this.listeners.get(trackId);
    if (!set) this.listeners.set(trackId, (set = new Set()));
    set.add(fn);
    const st = this.states.get(trackId);
    if (st) fn(st.frame);
    return () => {
      set!.delete(fn);
    };
  }

  subscribeActive(fn: ActiveListener): () => void {
    this.activeListeners.add(fn);
    fn(this.active);
    return () => this.activeListeners.delete(fn);
  }

  getActive(): ReadonlySet<string> {
    return this.active;
  }

  /** Current media time, extrapolated between coarse currentTime updates. */
  currentTime(now = performance.now()): number {
    const a = this.audio;
    if (!a) return 0;
    const t = a.currentTime;
    if (a.paused || a.seeking) {
      this.lastMediaTime = t;
      this.lastMediaNow = now;
      return t + this.offset;
    }
    if (t !== this.lastMediaTime) {
      this.lastMediaTime = t;
      this.lastMediaNow = now;
      return t + this.offset;
    }
    const ahead = Math.min(MAX_EXTRAPOLATE, ((now - this.lastMediaNow) / 1000) * a.playbackRate);
    return t + ahead + this.offset;
  }

  private kick = () => {
    if (!this.raf && typeof requestAnimationFrame !== 'undefined') {
      this.lastNow = 0;
      this.raf = requestAnimationFrame(this.tick);
    }
  };

  /** Advance one step. Exposed for tests; normally driven by requestAnimationFrame. */
  step(now: number): boolean {
    const data = this.data;
    const audio = this.audio;
    const dt = this.lastNow ? Math.min(0.1, (now - this.lastNow) / 1000) : 1;
    this.lastNow = now;

    const playing = !!audio && !audio.paused && !audio.ended && audio.readyState >= 2;
    const time = this.currentTime(now);
    const up = 1 - Math.exp(-dt / Math.max(1e-4, this.attack));
    const down = 1 - Math.exp(-dt / Math.max(1e-4, this.release));

    let moving = false;
    const nextActive = new Set<string>();

    for (const [id, st] of this.states) {
      const f = st.frame;
      if (!data) continue;
      if (playing) sampleTrack(data, f.track, time, st.raw);
      else st.raw.fill(0);
      for (let c = 0; c < st.raw.length; c++) {
        const cur = f.values[c];
        const target = st.raw[c];
        const next = cur + (target - cur) * (target > cur ? up : down);
        f.values[c] = Math.abs(next - target) < SETTLED ? target : next;
        if (f.values[c] !== target) moving = true;
      }
      f.level = f.values[0];
      f.time = time;
      f.playing = playing;
      f.active = playing && isActiveAt(f.track, time);
      if (f.active) nextActive.add(id);
      const fns = this.listeners.get(id);
      if (fns) for (const fn of fns) fn(f);
    }

    if (nextActive.size !== this.active.size || [...nextActive].some((id) => !this.active.has(id))) {
      this.active = nextActive;
      for (const fn of this.activeListeners) fn(this.active);
    }

    return playing || moving;
  }

  private tick = (now: number) => {
    this.raf = 0;
    if (this.step(now)) this.raf = requestAnimationFrame(this.tick);
  };
}

const EVENTS = ['play', 'playing', 'pause', 'seeked', 'seeking', 'ended', 'ratechange', 'loadeddata', 'timeupdate'] as const;
