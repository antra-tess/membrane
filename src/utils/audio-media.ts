/**
 * Audio as an OpenAI Responses `input_audio` part:
 * `{ type: 'input_audio', audio_url: 'data:<type>;base64,…' }`.
 *
 * The API takes it in a user message's content only (not in a function call's
 * output), as wav, mp3, m4a, webm or ogg. An inline data URL may hold up to
 * 50 MiB, and a request up to 64 MiB of decoded audio, earlier turns included.
 * Only models `responsesModelTakesAudio` names accept it; for any other model
 * the provider puts a note in each clip's place (`withoutResponsesAudio`).
 *
 * Audio stays in a conversation's history, and goes out again with every
 * request until it is compressed away. `capLiveAudio` keeps the newest clips,
 * within a count and a byte budget that is held under membrane's request byte
 * cap, and puts a note in place of each older one. So a long clip never makes
 * every later request refuse.
 *
 * Env:
 *   MEMBRANE_AUDIO_MAX_LIVE        clips kept attached, newest first (default 4)
 *   MEMBRANE_AUDIO_MAX_LIVE_BYTES  data-URL bytes of attached audio (default 40 MiB)
 */
import { requestByteCap } from './image-media.js';

const CANONICAL_AUDIO_TYPES: Readonly<Record<string, string>> = {
  'audio/mpeg': 'audio/mpeg', 'audio/mp3': 'audio/mpeg', 'audio/mpeg3': 'audio/mpeg', 'audio/x-mpeg-3': 'audio/mpeg',
  'audio/wav': 'audio/wav', 'audio/x-wav': 'audio/wav', 'audio/wave': 'audio/wav', 'audio/vnd.wave': 'audio/wav',
  'audio/ogg': 'audio/ogg', 'audio/opus': 'audio/ogg', 'application/ogg': 'audio/ogg',
  'audio/mp4': 'audio/mp4', 'audio/m4a': 'audio/mp4', 'audio/x-m4a': 'audio/mp4',
  'audio/webm': 'audio/webm',
};

const DEFAULT_MAX_LIVE = 4;
const DEFAULT_MAX_LIVE_BYTES = 40 * 1024 * 1024;
/** Room left under the request byte cap for what the request adds after the build. */
const REQUEST_CAP_MARGIN = 256 * 1024;

type JsonObject = Record<string, unknown>;
export type ResponsesAudioPart =
  | { type: 'input_audio'; audio_url: string }
  | { type: 'input_text'; text: string };

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function nonNegativeIntEnv(name: string, fallback: number): number {
  const raw = process.env[name]?.trim();
  if (!raw) return fallback;
  const n = Number(raw);
  return Number.isInteger(n) && n >= 0 ? n : fallback;
}

/** The type the API knows an audio media type by, or undefined for one it doesn't take. */
export function canonicalAudioType(mediaType: unknown): string | undefined {
  if (typeof mediaType !== 'string') return undefined;
  const key = mediaType.toLowerCase().split(';')[0]!.trim();
  return Object.prototype.hasOwnProperty.call(CANONICAL_AUDIO_TYPES, key) ? CANONICAL_AUDIO_TYPES[key] : undefined;
}

/** The decoded size of base64 text, its `=` padding taken off. */
function decodedBytes(base64: string): number {
  const padding = base64.endsWith('==') ? 2 : base64.endsWith('=') ? 1 : 0;
  return Math.max(0, Math.floor((base64.length * 3) / 4) - padding);
}

function sizeText(bytes: number): string {
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)}MB` : bytes >= 1024 ? `${Math.round(bytes / 1024)}KB` : `${bytes}B`;
}

export function audioNote(mediaType: string, bytes: number, why: string): { type: 'input_text'; text: string } {
  return { type: 'input_text', text: `[audio clip (${mediaType || 'unknown type'}, ~${sizeText(bytes)}): ${why}]` };
}

/** A membrane audio block, `{ type: 'audio', source: { type: 'base64', data, mediaType } }`, as a Responses part. */
export function responsesAudioPart(block: unknown): ResponsesAudioPart {
  const source = isObject(block) && isObject(block.source) ? block.source : undefined;
  const data = typeof source?.data === 'string' ? source.data : '';
  const declared = typeof source?.mediaType === 'string' ? source.mediaType
    : typeof source?.media_type === 'string' ? source.media_type : '';
  if (!data || source?.type !== 'base64') return audioNote(declared, 0, 'the recording was not carried');
  const mediaType = canonicalAudioType(declared);
  if (!mediaType) return audioNote(declared, decodedBytes(data), 'not sent: the API does not take this format');
  return { type: 'input_audio', audio_url: `data:${mediaType};base64,${data}` };
}

function dataUrlType(url: string): string {
  return /^data:([^;,]+)/.exec(url)?.[1] ?? '';
}

function urlBytes(url: string): number {
  return decodedBytes(url.slice(url.indexOf(',') + 1));
}

type AudioPlace = { item: number; part: number; url: string };

function audioPlaces(items: readonly unknown[]): AudioPlace[] {
  const found: AudioPlace[] = [];
  items.forEach((item, i) => {
    if (!isObject(item) || !Array.isArray(item.content)) return;
    item.content.forEach((part, j) => {
      if (isObject(part) && part.type === 'input_audio' && typeof part.audio_url === 'string') {
        found.push({ item: i, part: j, url: part.audio_url });
      }
    });
  });
  return found;
}

function replaceParts<T>(
  items: T[],
  replace: Map<string, { type: 'input_text'; text: string }>,
  onAltered?: (part: unknown) => void,
): T[] {
  if (replace.size === 0) return items;
  return items.map((item, i) => {
    if (!isObject(item) || !Array.isArray(item.content)) return item;
    let changed = false;
    const content = item.content.map((part, j) => {
      const next = replace.get(`${i}:${j}`);
      if (!next) return part;
      changed = true;
      onAltered?.(part);
      return next;
    });
    return changed ? ({ ...item, content } as T) : item;
  });
}

/**
 * Keep the newest `input_audio` parts, within the clip count and the byte
 * budget, and put a note in place of each older one. Returns the same array
 * when nothing changes; running it again changes nothing more.
 */
export function capLiveAudio<T>(items: T[], onAltered?: (part: unknown) => void): T[] {
  const found = audioPlaces(items);
  if (found.length === 0) return items;

  const audioBytes = found.reduce((sum, f) => sum + f.url.length, 0);
  const otherBytes = Math.max(0, JSON.stringify(items).length - audioBytes);
  const budget = Math.min(
    nonNegativeIntEnv('MEMBRANE_AUDIO_MAX_LIVE_BYTES', DEFAULT_MAX_LIVE_BYTES),
    Math.max(0, requestByteCap() - otherBytes - REQUEST_CAP_MARGIN),
  );
  const maxLive = nonNegativeIntEnv('MEMBRANE_AUDIO_MAX_LIVE', DEFAULT_MAX_LIVE);

  const replace = new Map<string, { type: 'input_text'; text: string }>();
  let used = 0;
  let kept = 0;
  for (let k = found.length - 1; k >= 0; k--) {
    const f = found[k]!;
    if (kept < maxLive && used + f.url.length <= budget) {
      used += f.url.length;
      kept += 1;
      continue;
    }
    const why = kept === 0 && maxLive > 0 && k === found.length - 1
      ? "not sent: too large for this request's size cap"
      : 'heard in an earlier turn; the recording is no longer attached';
    replace.set(`${f.item}:${f.part}`, audioNote(dataUrlType(f.url), urlBytes(f.url), why));
  }
  return replaceParts(items, replace, onAltered);
}

/** Every `input_audio` part as a note, for a model that doesn't take audio. */
export function withoutResponsesAudio<T>(items: T[], model: string, onAltered?: (part: unknown) => void): T[] {
  const found = audioPlaces(items);
  if (found.length === 0) return items;
  const replace = new Map<string, { type: 'input_text'; text: string }>();
  for (const f of found) {
    replace.set(`${f.item}:${f.part}`, audioNote(dataUrlType(f.url), urlBytes(f.url), `not sent: ${model} does not take audio`));
  }
  return replaceParts(items, replace, onAltered);
}
