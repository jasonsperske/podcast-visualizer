import { useEffect, useRef, useState, type PointerEvent as RPointerEvent, type ReactNode, type RefObject } from 'react';
import type { SectionReassignment, VizData, VizTrack } from '../lib';
import type { ReviewSuggestion } from './api';
import { colorClass } from './colors';
import { covered, spanTotal, subtractSpan, unionSpans, type Span } from './edits';

/** Pseudo-track id for the "Reviewed" lane. */
export const REVIEWED = '__reviewed__';

interface Selection {
  track: string;
  start: number;
  end: number;
}

interface Props {
  /** The data with all current edits applied (what the visualizers show). */
  data: VizData;
  audio: RefObject<HTMLAudioElement | null>;
  sections: SectionReassignment[];
  onSectionsChange: (sections: SectionReassignment[]) => void;
  reviewed: Span[];
  onReviewedChange: (reviewed: Span[]) => void;
  /** Shown as dashed markers on their lanes (track ids already resolved through merges). */
  suggestions?: ReviewSuggestion[];
}

const TICK_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
const DRAG_THRESHOLD = 4;

export function fmtTime(t: number, decimals = 1) {
  const m = Math.floor(t / 60);
  const s = (t - m * 60).toFixed(decimals).padStart(decimals ? 3 + decimals : 2, '0');
  return `${m}:${s}`;
}

function spanAt(spans: ArrayLike<number> | Span[], time: number): Span | null {
  if (Array.isArray(spans) && Array.isArray(spans[0])) {
    for (const [a, b] of spans as Span[]) if (time >= a && time < b) return [a, b];
    return null;
  }
  const s = spans as ArrayLike<number>;
  for (let i = 0; i < s.length; i += 2) if (time >= s[i] && time < s[i + 1]) return [s[i], s[i + 1]];
  return null;
}

/**
 * Timeline of every track's speaking segments. Click a segment (shift-click
 * for more) or drag across any time range, then hand the selection to one or
 * more other speakers, mark it as not speech, or mark it reviewed.
 */
export function SectionEditor({ data, audio, sections, onSectionsChange, reviewed, onReviewedChange, suggestions = [] }: Props) {
  const [zoom, setZoom] = useState(12); // px per second
  const [selection, setSelection] = useState<Selection[]>([]);
  const [targets, setTargets] = useState<string[]>([]);
  const [draft, setDraft] = useState<Selection | null>(null);
  const [follow, setFollow] = useState(true);
  const scrollerRef = useRef<HTMLDivElement>(null);
  const playheadRef = useRef<HTMLDivElement>(null);
  const drag = useRef<{ track: string; x: number; t: number; moved: boolean; additive: boolean } | null>(null);

  const width = Math.ceil(data.duration * zoom);
  const labelOf = (id: string) => (id === REVIEWED ? 'Reviewed' : (data.byId.get(id)?.label ?? id));

  // Drop selections/targets for tracks that no longer exist (e.g. after a merge).
  useEffect(() => {
    setSelection((sel) => sel.filter((s) => s.track === REVIEWED || data.byId.has(s.track)));
    setTargets((ts) => ts.filter((id) => data.byId.has(id)));
  }, [data]);

  // Playhead follows the audio without re-rendering.
  useEffect(() => {
    let raf = 0;
    const tick = () => {
      const a = audio.current;
      const ph = playheadRef.current;
      const sc = scrollerRef.current;
      if (a && ph && sc) {
        const x = a.currentTime * zoom;
        ph.style.transform = `translateX(${x}px)`;
        if (follow && !a.paused && (x < sc.scrollLeft || x > sc.scrollLeft + sc.clientWidth - 40)) {
          sc.scrollLeft = x - sc.clientWidth * 0.2;
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [audio, zoom, follow]);

  const setZoomKeepingCenter = (z: number) => {
    const sc = scrollerRef.current;
    if (sc) {
      const centre = (sc.scrollLeft + sc.clientWidth / 2) / zoom;
      requestAnimationFrame(() => (sc.scrollLeft = centre * z - sc.clientWidth / 2));
    }
    setZoom(z);
  };

  const timeAt = (e: { clientX: number; currentTarget: HTMLElement }) => {
    const rect = e.currentTarget.getBoundingClientRect();
    return Math.max(0, Math.min(data.duration, (e.clientX - rect.left) / zoom));
  };

  const seek = (t: number, play = false) => {
    const a = audio.current;
    if (!a) return;
    a.currentTime = t;
    if (play) void a.play();
  };

  const onPointerDown = (e: RPointerEvent<HTMLDivElement>, track: string) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { track, x: e.clientX, t: timeAt(e), moved: false, additive: e.shiftKey || e.metaKey || e.ctrlKey };
  };

  const onPointerMove = (e: RPointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d) return;
    if (!d.moved && Math.abs(e.clientX - d.x) < DRAG_THRESHOLD) return;
    d.moved = true;
    const t = timeAt(e);
    setDraft({ track: d.track, start: Math.min(d.t, t), end: Math.max(d.t, t) });
  };

  const onPointerUp = (e: RPointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    let item: Selection | null = null;
    if (d.moved) {
      const t = timeAt(e);
      item = { track: d.track, start: Math.min(d.t, t), end: Math.max(d.t, t) };
    } else {
      const seg = d.track === REVIEWED ? spanAt(reviewed, d.t) : spanAt(data.byId.get(d.track)!.segments, d.t);
      if (seg) item = { track: d.track, start: seg[0], end: seg[1] };
      else seek(d.t);
    }
    setDraft(null);
    if (!item) {
      if (!d.additive) setSelection([]);
      return;
    }
    const it = item;
    const same = (s: Selection) => s.track === it.track && s.start === it.start && s.end === it.end;
    setSelection((sel) => (d.additive ? (sel.some(same) ? sel.filter((s) => !same(s)) : [...sel, it]) : [it]));
  };

  const speech = selection.filter((s) => s.track !== REVIEWED);
  const apply = (to: string[]) => {
    onSectionsChange([...sections, ...speech.map((s) => ({ from: s.track, start: s.start, end: s.end, to }))]);
    setSelection([]);
  };
  const markReviewed = (on: boolean) => {
    let r = reviewed;
    for (const s of selection) r = on ? unionSpans([...r, [s.start, s.end]]) : subtractSpan(r, s.start, s.end);
    onReviewedChange(r.map(([a, b]) => [Math.round(a * 100) / 100, Math.round(b * 100) / 100]));
    setSelection([]);
  };

  const selSeconds = selection.reduce((n, s) => n + s.end - s.start, 0);
  const selFrom = [...new Set(speech.map((s) => s.track))];
  const allReviewed = selection.every((s) => covered(reviewed, s.start, s.end) >= s.end - s.start - 0.01);
  const tickStep = TICK_STEPS.find((s) => s * zoom >= 70) ?? 1200;
  const reviewedPct = data.duration ? Math.round((spanTotal(reviewed) / data.duration) * 100) : 0;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setSelection([]);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const lane = (id: string, className: string, spans: Span[], extra?: ReactNode) => (
    <div
      key={id}
      className={`section-lane ${className}`}
      onPointerDown={(e) => onPointerDown(e, id)}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={() => ((drag.current = null), setDraft(null))}
      onDoubleClick={(e) => seek(timeAt(e), true)}
    >
      {spans.map(([a, b]) => (
        <div key={a} className="seg" style={{ left: a * zoom, width: Math.max(2, (b - a) * zoom) }} />
      ))}
      {extra}
      {[...selection.filter((s) => s.track === id), ...(draft?.track === id ? [draft] : [])].map((s, i) => (
        <div key={`sel${i}`} className="sel" style={{ left: s.start * zoom, width: Math.max(2, (s.end - s.start) * zoom) }} />
      ))}
    </div>
  );

  const segs = (t: VizTrack) => {
    const out: Span[] = [];
    for (let i = 0; i < t.segments.length; i += 2) out.push([t.segments[i], t.segments[i + 1]]);
    return out;
  };

  return (
    <section className="panel sections" aria-label="Timeline editor">
      <div className="panel-head">
        <h2>Timeline</h2>
        <div className="sections-toolbar">
          <label>
            Zoom{' '}
            <input type="range" min={1} max={120} value={zoom} onChange={(e) => setZoomKeepingCenter(+e.target.value)} />
          </label>
          <label>
            <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow playhead
          </label>
          <span className="reviewed-meter" title="Only reviewed time is used to train voice profiles">
            {reviewedPct}% reviewed
          </span>
          <button type="button" onClick={() => onReviewedChange([[0, Math.round(data.duration * 100) / 100]])} disabled={reviewedPct >= 100}>
            Mark all reviewed
          </button>
          <button type="button" onClick={() => onReviewedChange([])} disabled={!reviewed.length}>
            Clear reviewed
          </button>
        </div>
      </div>
      <p className="hint">
        Click a segment to select it (shift-click to add more), or drag across a lane to select a time range. Double-click to play from
        there. Esc clears. Mark stretches <em>Reviewed</em> once you've listened and they're right: that's what trains voice profiles.
      </p>

      <div className="sections-body">
        <div className="sections-labels">
          <div className="ruler-spacer" />
          <div className="lane-label reviewed-label">✓ Reviewed</div>
          {data.tracks.map((t) => (
            <div key={t.id} className={`lane-label ${colorClass(data.tracks, t)}`} title={t.id}>
              {t.label}
            </div>
          ))}
        </div>
        <div className="sections-scroller" ref={scrollerRef}>
          <div className="sections-content" style={{ width }}>
            <div className="ruler" onPointerDown={(e) => seek(timeAt(e))}>
              {Array.from({ length: Math.floor(data.duration / tickStep) + 1 }, (_, i) => (
                <span key={i} style={{ left: i * tickStep * zoom }}>
                  {fmtTime(i * tickStep, 0)}
                </span>
              ))}
            </div>
            {lane(REVIEWED, 'reviewed-lane', reviewed)}
            {data.tracks.map((t) =>
              lane(
                t.id,
                colorClass(data.tracks, t),
                segs(t),
                suggestions
                  .filter((s) => s.track === t.id)
                  .map((s) => (
                    <div
                      key={`sg${s.start}`}
                      className="sugg"
                      title={s.reason}
                      style={{ left: s.start * zoom, width: Math.max(4, (s.end - s.start) * zoom) }}
                    />
                  )),
              ),
            )}
            <div className="playhead" ref={playheadRef} />
          </div>
        </div>
      </div>

      {selection.length > 0 && (
        <div className="sections-actions">
          <div>
            <strong>{selection.length === 1 ? '1 range' : `${selection.length} ranges`}</strong>
            {' · '}
            {selSeconds.toFixed(1)}s{selFrom.length ? ` from ${selFrom.map(labelOf).join(', ')}` : ''}
            {selection.length === 1 && (
              <span className="hint">
                {' '}
                ({fmtTime(selection[0].start)}–{fmtTime(selection[0].end)})
              </span>
            )}
          </div>
          {speech.length > 0 && (
            <div className="targets" role="group" aria-label="Reassign to">
              <span>Give to:</span>
              {data.tracks
                .filter((t) => !(selFrom.length === 1 && selFrom[0] === t.id))
                .map((t) => {
                  const on = targets.includes(t.id);
                  return (
                    <button
                      key={t.id}
                      type="button"
                      aria-pressed={on}
                      className={`chip ${colorClass(data.tracks, t)}${on ? ' on' : ''}`}
                      onClick={() => setTargets(on ? targets.filter((x) => x !== t.id) : [...targets, t.id])}
                    >
                      {t.label}
                    </button>
                  );
                })}
            </div>
          )}
          <div className="row">
            <button type="button" onClick={() => seek(Math.min(...selection.map((s) => s.start)), true)}>
              ▶ Play
            </button>
            {speech.length > 0 && (
              <>
                <button type="button" className="primary" disabled={!targets.length} onClick={() => apply(targets)}>
                  Reassign{targets.length > 1 ? ` to ${targets.length} speakers` : ''}
                </button>
                <button type="button" onClick={() => apply([])} title="Remove this activity from every speaker">
                  Not speech
                </button>
              </>
            )}
            {allReviewed ? (
              <button type="button" onClick={() => markReviewed(false)}>
                Unmark reviewed
              </button>
            ) : (
              <button type="button" onClick={() => markReviewed(true)}>
                ✓ Mark reviewed
              </button>
            )}
            <button type="button" onClick={() => setSelection([])}>
              Clear selection
            </button>
          </div>
        </div>
      )}

      {sections.length > 0 && (
        <details className="applied">
          <summary>
            {sections.length} reassigned section{sections.length === 1 ? '' : 's'}
          </summary>
          <ol>
            {sections.map((s, i) => (
              <li key={i}>
                <button type="button" className="link" onClick={() => seek(s.start, true)}>
                  {fmtTime(s.start)}–{fmtTime(s.end)}
                </button>{' '}
                {labelOf(s.from)} → {s.to.length ? s.to.map(labelOf).join(' + ') : <em>not speech</em>}{' '}
                <button type="button" className="x" aria-label="Undo" onClick={() => onSectionsChange(sections.filter((_, j) => j !== i))}>
                  ×
                </button>
              </li>
            ))}
          </ol>
          <button type="button" onClick={() => onSectionsChange([])}>
            Remove all section edits
          </button>
        </details>
      )}
    </section>
  );
}
