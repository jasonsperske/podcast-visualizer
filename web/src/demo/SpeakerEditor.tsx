import { encodeViz, type TrackKind, type VizData, type VizTrack } from '../lib';
import type { EpisodeDetail, VoiceMatch, VoiceSummary } from './api';
import { colorClass } from './colors';
import { NO_EDITS, rootOf, type Edits, type TrackEdit } from './edits';

/** Same rule as analyzer/podviz/library.py:slug, so names map to the same profile. */
export function slug(name: string) {
  return (
    name
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'voice'
  );
}

function activeSeconds(t: VizTrack) {
  let s = 0;
  for (let i = 0; i < t.segments.length; i += 2) s += t.segments[i + 1] - t.segments[i];
  return s;
}

function longestSegmentStart(t: VizTrack): number | null {
  let best = -1;
  let start: number | null = null;
  for (let i = 0; i < t.segments.length; i += 2) {
    const len = t.segments[i + 1] - t.segments[i];
    if (len > best) [best, start] = [len, t.segments[i]];
  }
  return start;
}

export function fmtDuration(sec: number) {
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.round(sec % 60);
  return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s`;
}

interface Props {
  /** The original, unedited data. */
  data: VizData;
  /** The data after edits. */
  edited: VizData;
  edits: Edits;
  onChange: (e: Edits, coalesceKey?: string) => void;
  /** Seek to `time` and play. */
  onPreview: (time: number) => void;
  fileName: string;
  voices: VoiceSummary[];
  /** Last tuning run's suggestions, keyed by (root) track id. */
  matches?: Record<string, VoiceMatch>;
  /** Names the analyzer applied from profiles. */
  applied?: Record<string, VoiceMatch>;
  reviewedSeconds: number;
  enrolled?: NonNullable<NonNullable<EpisodeDetail['voices']>['enrolled']>;
}

const KINDS: { value: TrackKind; label: string }[] = [
  { value: 'voice', label: 'Speaker' },
  { value: 'background', label: 'Background' },
  { value: 'music', label: 'Music' },
  { value: 'other', label: 'Other' },
];

/** What `podviz tune` will do with this track (mirrors voices.profile_id_for). */
function training(t: VizTrack, e: TrackEdit | undefined, applied: VoiceMatch | undefined, reviewed: boolean, voices: VoiceSummary[]) {
  if ((e?.kind ?? t.kind) !== 'voice') return null;
  if (e?.enroll === false) return { trains: null, text: 'Not used for voice profiles' };
  const typed = e?.label?.trim();
  let id: string | null = null;
  let name = '';
  if (typed) [id, name] = [slug(typed), typed];
  else if (applied?.match && reviewed) [id, name] = [applied.match, applied.name ?? t.label];
  if (!id) {
    return {
      trains: null,
      text: applied?.match ? `Auto-named; mark time reviewed to confirm “${applied.name}”` : 'Name this speaker to build a voice profile',
    };
  }
  const v = voices.find((x) => x.id === id);
  return {
    trains: id,
    text: v ? `Adds to “${v.name}” (${fmtDuration(v.seconds)} from ${v.sources.length} episode${v.sources.length === 1 ? '' : 's'})` : `Creates voice profile “${name}”`,
  };
}

export function SpeakerEditor({ data, edited, edits, onChange, onPreview, fileName, voices, matches = {}, applied = {}, reviewedSeconds, enrolled = {} }: Props) {
  const te = edits.tracks;
  const update = (id: string, patch: TrackEdit, coalesce?: string) => {
    const next = { ...te, [id]: { ...te[id], ...patch } };
    const e = next[id];
    if (!e.label) delete e.label;
    if (!e.kind || e.kind === data.byId.get(id)?.kind) delete e.kind;
    if (!e.mergeInto) delete e.mergeInto;
    if (e.enroll !== false) delete e.enroll;
    if (!Object.keys(e).length) delete next[id];
    onChange({ ...edits, tracks: next }, coalesce);
  };

  const download = () => {
    const blob = new Blob([JSON.stringify(encodeViz(edited))], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = fileName;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };

  return (
    <section className="panel speakers-panel" aria-label="Speakers">
      <div className="panel-head">
        <h2>Speakers</h2>
      </div>
      <datalist id="voice-names">
        {voices.map((v) => (
          <option key={v.id} value={v.name} />
        ))}
      </datalist>
      <ul className="speaker-rows">
        {data.tracks.map((t) => {
          const root = rootOf(t.id, te, data);
          const merged = root !== t.id;
          const sample = longestSegmentStart(t);
          const m = !merged ? matches[t.id] : undefined;
          const current = te[t.id]?.label?.trim() || t.label;
          const tr = merged ? null : training(t, te[t.id], applied[t.id], reviewedSeconds > 0, voices);
          const cls = colorClass(edited.tracks, edited.byId.get(root) ?? t);
          return (
            <li key={t.id} className={`speaker-row ${cls}${merged ? ' merged' : ''}`}>
              <div className="row-main">
                <span className="swatch" aria-hidden />
                <input
                  type="text"
                  list="voice-names"
                  value={te[t.id]?.label ?? ''}
                  placeholder={t.label}
                  disabled={merged}
                  aria-label={`Name for ${t.id}`}
                  onChange={(e) => update(t.id, { label: e.target.value }, `label:${t.id}`)}
                />
                <button type="button" disabled={sample == null} onClick={() => sample != null && onPreview(sample)} title="Play their longest stretch">
                  ▶
                </button>
              </div>
              <div className="row-meta">
                <span className="id">{t.id}</span> · {fmtDuration(activeSeconds(t))} active
                {applied[t.id]?.match && (
                  <span className="hint" title={`similarity ${applied[t.id].similarity}`}>
                    {' '}
                    · auto-named
                  </span>
                )}
              </div>
              <label className="row-merge">
                Type{' '}
                <select
                  value={te[t.id]?.kind ?? t.kind}
                  disabled={merged}
                  aria-label={`What ${current} is`}
                  onChange={(e) => update(t.id, { kind: e.target.value as TrackKind })}
                >
                  {KINDS.map((k) => (
                    <option key={k.value} value={k.value}>
                      {k.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="row-merge">
                Merge into{' '}
                <select value={te[t.id]?.mergeInto ?? ''} aria-label={`Merge ${t.id} into`} onChange={(e) => update(t.id, { mergeInto: e.target.value })}>
                  <option value="">— keep separate —</option>
                  {data.tracks
                    .filter((o) => o.id !== t.id && rootOf(o.id, te, data) !== t.id)
                    .map((o) => (
                      <option key={o.id} value={o.id}>
                        {te[o.id]?.label || o.label}
                      </option>
                    ))}
                </select>
              </label>
              {m?.match && m.name !== current && (
                <div className="suggestion">
                  Sounds like <strong>{m.name}</strong> <span className="hint">({m.similarity.toFixed(2)})</span>{' '}
                  <button type="button" onClick={() => update(t.id, { label: m.name! })}>
                    Use name
                  </button>
                </div>
              )}
              {m?.sameAs?.filter((o) => data.byId.has(o) && rootOf(o, te, data) !== t.id).map((o) => (
                <div key={o} className="suggestion">
                  Same voice as <strong>{te[o]?.label || data.byId.get(o)!.label}</strong>?{' '}
                  <button type="button" onClick={() => update(t.id, { mergeInto: o })}>
                    Merge
                  </button>
                </div>
              ))}
              {!m?.match && m && (
                <div className="row-meta hint">
                  No profile match (closest {voices.find((v) => v.id === m.candidates[0]?.[0])?.name ?? m.candidates[0]?.[0]} {m.similarity.toFixed(2)})
                </div>
              )}
              {tr && (
                <label className={`training${tr.trains ? ' on' : ''}`}>
                  <input
                    type="checkbox"
                    checked={te[t.id]?.enroll !== false}
                    onChange={(e) => update(t.id, { enroll: e.target.checked })}
                    aria-label={`Use ${current} for voice profiles`}
                  />{' '}
                  {tr.text}
                </label>
              )}
              {tr?.trains && enrolled[t.id]?.skipped && enrolled[t.id].profile === tr.trains && (
                <div className="row-meta warn">Last tuning skipped this speaker: {enrolled[t.id].skipped}.</div>
              )}
            </li>
          );
        })}
      </ul>
      <div className="editor-actions">
        <button type="button" onClick={download}>
          Download edited .viz.json
        </button>
        <button
          type="button"
          onClick={() => onChange({ ...NO_EDITS, reviewed: edits.reviewed })}
          disabled={!Object.keys(te).length && !edits.sections.length}
        >
          Reset speaker edits
        </button>
      </div>
    </section>
  );
}
