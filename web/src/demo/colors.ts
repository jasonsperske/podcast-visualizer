import type { VizTrack } from '../lib';

/** CSS color class for a track: voices cycle through 4 palettes, everything else is "ambient". */
export function colorClass(tracks: VizTrack[], t: VizTrack): string {
  const i = tracks.filter((x) => x.kind === 'voice').indexOf(t);
  return i >= 0 ? `speaker-${i % 4}` : 'ambient';
}
