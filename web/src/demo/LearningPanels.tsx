import type { VizData } from "../lib";
import type { EpisodeDetail, Library, ReviewSuggestion } from "./api";
import { covered, rootOf, unionSpans, type Edits } from "./edits";
import { fmtTime } from "./SectionEditor";
import { fmtDuration } from "./SpeakerEditor";

function ago(iso: string | null | undefined) {
  if (!iso) return "never";
  const s = (Date.now() - Date.parse(iso)) / 1000;
  if (s < 90) return "just now";
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 129600) return `${Math.round(s / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

/** Suggestions from the last tuning run that still apply to the current edits, with ids resolved through merges. */
export function openSuggestions(
  review: EpisodeDetail["review"],
  original: VizData,
  edits: Edits,
): ReviewSuggestion[] {
  if (!review) return [];
  return review.suggestions
    .map((s) => ({
      ...s,
      track: rootOf(s.track, edits.tracks, original),
      suggest: s.suggest && rootOf(s.suggest, edits.tracks, original),
    }))
    .filter((s) => s.track !== s.suggest)
    .filter(
      (s) => covered(edits.reviewed, s.start, s.end) < (s.end - s.start) * 0.9,
    )
    .filter(
      (s) =>
        !edits.sections.some(
          (x) =>
            rootOf(x.from, edits.tracks, original) === s.track &&
            x.start <= s.start + 0.5 &&
            x.end >= s.end - 0.5,
        ),
    );
}

interface ReviewProps {
  suggestions: ReviewSuggestion[];
  generatedAt: string | null;
  data: VizData;
  edits: Edits;
  onChange: (e: Edits) => void;
  onPlay: (t: number) => void;
}

/** Stretches the last tuning run thinks are mislabeled. */
export function ReviewPanel({
  suggestions,
  generatedAt,
  data,
  edits,
  onChange,
  onPlay,
}: ReviewProps) {
  const label = (id: string) => data.byId.get(id)?.label ?? id;
  const give = (s: ReviewSuggestion, to: string[]) =>
    onChange({
      ...edits,
      sections: [
        ...edits.sections,
        { from: s.track, start: s.start, end: s.end, to },
      ],
    });
  const ok = (s: ReviewSuggestion) =>
    onChange({
      ...edits,
      reviewed: unionSpans([...edits.reviewed, [s.start, s.end]]),
    });
  return (
    <section className="panel review-panel" aria-label="Review suggestions">
      <div className="panel-head">
        <h2>Check these</h2>
        <span className="hint">from tuning {ago(generatedAt)}</span>
      </div>
      {!suggestions.length ? (
        <p className="hint">
          {generatedAt
            ? "Nothing left to check."
            : "Run podviz tune to get suggestions."}
        </p>
      ) : (
        <ul className="review-list">
          {suggestions.slice(0, 50).map((s) => (
            <li key={`${s.track}${s.start}`}>
              <div>
                <button
                  type="button"
                  className="link"
                  onClick={() => onPlay(s.start)}
                >
                  ▶ {fmtTime(s.start)}
                </button>{" "}
                <strong>{label(s.track)}</strong>: {s.reason}
                {s.suggest ? (
                  <>
                    {" "}
                    (sounds like <strong>{label(s.suggest)}</strong>)
                  </>
                ) : null}
              </div>
              <div className="row">
                {s.suggest && data.byId.has(s.suggest) && (
                  <button type="button" onClick={() => give(s, [s.suggest!])}>
                    Give to {label(s.suggest)}
                  </button>
                )}
                <button type="button" onClick={() => give(s, [])}>
                  Not speech
                </button>
                <button
                  type="button"
                  onClick={() => ok(s)}
                  title="It's right: mark this stretch reviewed"
                >
                  ✓ Correct
                </button>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

interface LibraryProps {
  library: Library;
  current: string;
}

/** Voice profiles and what's waiting for the next tuning run. */
export function LearningPanel({ library, current }: LibraryProps) {
  const pending = library.episodes.filter((e) => e.pending);
  const cfg = library.voiceConfig;
  return (
    <section className="panel learning-panel" aria-label="Voice profiles">
      <div className="panel-head">
        <h2>Voice profiles</h2>
        <span className="hint">tuned {ago(library.tune?.runAt)}</span>
      </div>
      {library.voices.length ? (
        <ul className="voice-list">
          {library.voices.map((v) => (
            <li key={v.id}>
              <strong>{v.name}</strong>{" "}
              <span className="hint">{fmtDuration(v.seconds)}</span>
              <div className="hint">
                {v.sources.map((s) => (
                  <span
                    key={s.episode + s.track}
                    className={s.episode === current ? "here" : undefined}
                  >
                    {s.episode}
                    {s.consistency
                      ? ` (${Math.round(s.consistency * 100)}% consistent)`
                      : ""}
                  </span>
                ))}
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <p className="hint">
          No profiles yet. Name speakers, mark what you've checked as reviewed,
          then run a tuning pass.
        </p>
      )}
      {cfg && (
        <p className="hint">
          Match threshold {cfg.threshold}
          {cfg.calibrated
            ? cfg.separable
              ? " (calibrated, voices separate cleanly)"
              : " (calibrated, some voices overlap)"
            : " (default)"}
        </p>
      )}
      <div className={`pending${pending.length ? " has" : ""}`}>
        {pending.length ? (
          <>
            <strong>
              {pending.length} episode{pending.length === 1 ? "" : "s"} with
              edits not yet processed
            </strong>
            <ul>
              {pending.map((e) => (
                <li key={e.id}>
                  {e.title}{" "}
                  <span className="hint">
                    rev {e.revision}
                    {e.tunedRevision != null
                      ? `, last tuned rev ${e.tunedRevision}`
                      : ""}
                  </span>
                </li>
              ))}
            </ul>
            <p>
              Run <code>podviz tune</code> to update voice profiles and
              suggestions.
            </p>
          </>
        ) : (
          <span className="hint">All saved edits have been processed.</span>
        )}
      </div>
    </section>
  );
}
