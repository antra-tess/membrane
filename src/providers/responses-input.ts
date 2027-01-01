import type { ProviderRequest } from '../types/index.js';
import type { DocumentContent, TextContent } from '../types/content.js';
import { inlineDataPlaceholder } from '../formatters/normalize-tool-pairs.js';
import { isPdf, responsesDocumentNote, type NotedDocument } from '../utils/document-media.js';
import { isRawItemCarrier } from '../utils/fidelity.js';
import { imageForRequest, urlImageForRequest } from '../utils/image-media.js';
import { carriesAnthropicServerBlock } from '../utils/anthropic-server-blocks.js';
import type { OpenAIResponsesInputItem } from './openai-responses-api.js';

type JsonObject = Record<string, unknown>;

function isNormalizedPart(block: unknown): boolean {
  return isObject(block) && (
    ['text', 'image', 'tool_use', 'tool_result', 'redacted_thinking'].includes(asString(block.type))
    || carriesAnthropicServerBlock(block)
  );
}

/**
 * The items whose encrypted history may hold a call. OpenAI's SDK types list
 * only `compaction`; its Codex client also reads `compaction_summary`, as
 * another name for it, and `context_compaction`. `compaction_trigger` only asks
 * for a compaction, and holds no history.
 */
const COMPACTION_TYPES = ['compaction', 'compaction_summary', 'context_compaction'];

/**
 * The positions in `items` of the tool outputs that aren't sent: each
 * `function_call_output` or `custom_tool_call_output` whose `call_id` no call
 * item in the input carries, before or after it. The Codex backend refuses a
 * request holding such a `function_call_output`.
 *
 * Only what is certain counts, since losing a real result is worse than
 * sending one the API refuses. So these are all sent: an output of another
 * type, one without a `call_id` (the API's types allow null), one whose id a
 * call of any type carries, a second output for a call, every output where the
 * input holds an `item_reference`, which may stand for the call, and every
 * output after a compaction item (COMPACTION_TYPES), whose encrypted history
 * may hold the call. So after a compaction item an output whose call really is
 * missing is sent too.
 */
export function callLessToolOutputs(items: readonly unknown[]): Set<number> {
  const called = new Set<unknown>();
  const outputs: Array<[number, string]> = [];
  let compacted = false;
  for (const [index, item] of items.entries()) {
    if (!isObject(item)) continue;
    if (isItemReference(item)) return new Set();
    if (COMPACTION_TYPES.includes(asString(item.type))) {
      compacted = true;
    } else if (item.type === 'function_call_output' || item.type === 'custom_tool_call_output') {
      if (!compacted && typeof item.call_id === 'string' && item.call_id !== '') outputs.push([index, item.call_id]);
    } else if (asString(item.type).endsWith('_call')) {
      called.add(item.call_id);
    }
  }
  return new Set(outputs.filter(([, id]) => !called.has(id)).map(([index]) => index));
}

/** `type` is optional on an `item_reference`, which otherwise holds only an `id`. */
function isItemReference(item: JsonObject): boolean {
  return item.type === 'item_reference'
    || ((item.type === undefined || item.type === null) && item.role === undefined && typeof item.id === 'string');
}

/**
 * Whether a request's provider params continue an earlier response or a stored
 * conversation, where the call of an output in this input may lie.
 */
export function continuesEarlierResponse(params: Record<string, unknown> | undefined): boolean {
  return Boolean(params?.previous_response_id || params?.conversation);
}

/**
 * The input items for messages in normalized form, as the subscription
 * adapter sends them. A tool output whose call isn't in the input is left out
 * (callLessToolOutputs) unless `continuesEarlier` says the request continues
 * an earlier response, and `onDropped` hears once of the block or item it came
 * from.
 */
export function normalizeResponsesInput(
  messages: ProviderRequest['messages'],
  onDropped?: (block?: unknown) => void,
  continuesEarlier = false,
): OpenAIResponsesInputItem[] {
  const output: unknown[] = [];
  // Where each output item came from, by position: the tool_result block it
  // was converted from, or the item handed in.
  const source: unknown[] = [];
  // What converting each item changed, by position. Told to onDropped only if
  // the item is sent: one left out is reported once, as a whole.
  const changes: unknown[][] = [];
  const convert = (from: JsonObject) => {
    const changed: unknown[] = [];
    const item = normalizeStandaloneItem(from, (block) => changed.push(block));
    source[output.length] = from;
    changes[output.length] = changed;
    output.push(item);
  };

  for (const rawMessage of messages as unknown[]) {
    if (!isObject(rawMessage)) {
      output.push(rawMessage);
      continue;
    }
    if (rawMessage.type !== 'message' && rawMessage.role === undefined) {
      convert(rawMessage);
      continue;
    }

    if (Array.isArray(rawMessage.content) && !rawMessage.content.some(isNormalizedPart)) {
      const content = nativeParts(rawMessage.content, onDropped);
      output.push(content === rawMessage.content ? rawMessage : { ...rawMessage, content });
      continue;
    }
    const role = typeof rawMessage.role === 'string' ? rawMessage.role : 'user';
    const blocks = Array.isArray(rawMessage.content)
      ? rawMessage.content
      : typeof rawMessage.content === 'string'
        ? [{ type: 'text', text: rawMessage.content }]
        : [];
    let parts: unknown[] = [];
    const flush = () => {
      if (parts.length === 0) return;
      output.push({
        type: 'message',
        ...rawMessage,
        role,
        content: parts,
      });
      parts = [];
    };

    for (const rawBlock of blocks) {
      if (!isObject(rawBlock)) {
        onDropped?.();
        continue;
      }
      if (carriesAnthropicServerBlock(rawBlock)) {
        onDropped?.(rawBlock);
        continue;
      }
      if (rawBlock.type === 'text') {
        parts.push({ type: role === 'assistant' ? 'output_text' : 'input_text', text: asString(rawBlock.text) });
      } else if (rawBlock.type === 'image') {
        const part = responsesImagePart(rawBlock);
        if (part && role !== 'assistant') {
          parts.push(part);
          if (part.type !== 'input_image') onDropped?.(rawBlock);
        } else onDropped?.(rawBlock);
      } else if (rawBlock.type === 'tool_use') {
        flush();
        output.push(normalizeStandaloneItem(rawBlock, onDropped));
      } else if (rawBlock.type === 'tool_result') {
        flush();
        convert(rawBlock);
      } else if (rawBlock.type === 'redacted_thinking') {
        flush();
        output.push(reasoningInputItem(rawBlock));
      } else {
        const part = nativePart(rawBlock);
        if (part !== rawBlock) onDropped?.(rawBlock);
        parts.push(part);
      }
    }
    flush();
  }

  const callLess = continuesEarlier ? new Set<number>() : callLessToolOutputs(output);
  return output.filter((item, index) => {
    if (callLess.has(index)) {
      onDropped?.(source[index] ?? item);
      return false;
    }
    changes[index]?.forEach((block) => onDropped?.(block));
    return true;
  }) as OpenAIResponsesInputItem[];
}

function normalizeStandaloneItem(item: JsonObject, onDropped?: (block?: unknown) => void): unknown {
  if (item.type === 'tool_use') {
    if (item.input !== undefined && !isObject(item.input)) onDropped?.(item);
    return {
      type: 'function_call',
      call_id: asString(item.id),
      name: asString(item.name),
      arguments: JSON.stringify(isObject(item.input) ? item.input : {}),
    };
  }
  if (item.type === 'tool_result') {
    const { output, loses } = responsesToolOutput(item.content);
    // A function_call_output has no error flag, so a failed result reads as a plain one.
    if (loses || item.isError === true || item.is_error === true) onDropped?.(item);
    return {
      type: 'function_call_output',
      call_id: asString(item.toolUseId) || asString(item.tool_use_id),
      output,
    };
  }
  if (item.type === 'redacted_thinking') {
    return reasoningInputItem(item);
  }
  if (item.type === 'function_call_output' && Array.isArray(item.output)) {
    const output = nativeParts(item.output, onDropped);
    return output === item.output ? item : { ...item, output };
  }
  return item;
}

/** `summary` is a required field on a Responses reasoning input item (an
 * empty array means no summaries); omitting it 400s with
 * "Missing required parameter: 'input[N].summary'". */
function reasoningInputItem(block: JsonObject): unknown {
  const raw = block.rawItem;
  if (isObject(raw) && raw.type === 'reasoning') return raw;
  return { type: 'reasoning', summary: [], encrypted_content: asString(block.data) };
}

/**
 * Responses accepts a `function_call_output`'s `output` as a string or as an
 * array of input_text / input_image / input_file parts. Stringified media
 * reaches the model as base64 text: no vision, and about a token per two
 * characters. So an image goes as its part, and a document, audio or video
 * block with inline data as a note.
 *
 * The array is only for an image or a PDF that may go as a file. Other content
 * keeps its string form, since some compatible servers take only a string.
 *
 * `onPdf` is for a caller that puts a PDF in place of its note (`attachPdfs`)
 * and reports the ones that stay notes. Without it a PDF is noted as any
 * document is, and `loses` covers it.
 */
export function responsesToolOutput(
  content: unknown,
  onPdf?: (document: Omit<NotedDocument, 'index'>) => void,
): { output: unknown; loses: boolean } {
  if (typeof content === 'string') return { output: content, loses: false };
  if (!Array.isArray(content)) return { output: JSON.stringify(content ?? null), loses: false };
  const mayGoAsFile = (block: JsonObject) =>
    onPdf !== undefined && block.type === 'document' && isPdf(block as unknown as DocumentContent);
  if (!content.some((block) => isObject(block) &&
    (block.type === 'image' || block.type === 'input_image' || mayGoAsFile(block)))) {
    return {
      output: JSON.stringify(content.map((block) => {
        const note = isObject(block) ? inlineMediaNote(block) : undefined;
        return note === undefined ? block : { type: 'text', text: note };
      })),
      loses: content.some((block) =>
        typeof block !== 'string' && !(isObject(block) && (block.type === 'text' || block.type === 'input_text'))),
    };
  }
  let loses = false;
  const parts: unknown[] = [];
  for (const block of content) {
    if (typeof block === 'string') {
      parts.push({ type: 'input_text', text: block });
    } else if (!isObject(block)) {
      loses = true;
    } else if (block.type === 'text') {
      if (isRawItemCarrier(block as unknown as TextContent)) loses = true;
      parts.push({ type: 'input_text', text: asString(block.text) });
    } else if (block.type === 'image') {
      const part = responsesImagePart(block);
      if (part?.type !== 'input_image') loses = true;
      parts.push(part ?? { type: 'input_text', text: UNUSABLE_IMAGE_SOURCE_TEXT });
    } else if (block.type === 'input_text') {
      parts.push(block);
    } else if (block.type === 'input_image') {
      const part = nativePart(block);
      if (part !== block) loses = true;
      parts.push(part);
    } else {
      if (mayGoAsFile(block)) {
        onPdf!({ block: block as unknown as DocumentContent, content: parts, at: parts.length });
        // Text on Anthropic's form of a document, which a file part has no place for.
        if (block.title || block.context) loses = true;
      } else loses = true;
      parts.push({ type: 'input_text', text: inlineMediaNote(block) ?? JSON.stringify(block) });
    }
  }
  return { output: parts, loses };
}

/** The note for a block with inline data, which names a document's file; undefined for any other block. */
function inlineMediaNote(block: JsonObject): string | undefined {
  const note = inlineDataPlaceholder(block);
  return note && block.type === 'document' ? responsesDocumentNote(block as unknown as DocumentContent).text : note;
}

const UNUSABLE_IMAGE_SOURCE_TEXT =
  '[system: an image in this tool result was NOT shown to you. This request couldn\'t carry it, ' +
  'so you are not seeing it.]';

type ResponsesImagePart = { type: 'input_image'; image_url: string } | { type: 'input_text'; text: string };

function responsesImagePart(block: JsonObject): ResponsesImagePart | undefined {
  const source = isObject(block.source) ? block.source : undefined;
  if (!source) return typeof block.image_url === 'string' && block.image_url ? urlPart(block.image_url) : undefined;
  if (source.type === 'url') {
    const url = asString(source.url);
    return url ? urlPart(url) : undefined;
  }
  if (source.type !== 'base64') return undefined;
  const data = asString(source.data);
  const { mediaType, placeholder } = imageForRequest(data, source.mediaType ?? source.media_type);
  return placeholder
    ? { type: 'input_text', text: placeholder.text }
    : { type: 'input_image', image_url: `data:${mediaType};base64,${data}` };
}

function urlPart(url: string): ResponsesImagePart {
  const image = urlImageForRequest(url);
  return image.placeholder ? { type: 'input_text', text: image.placeholder.text } : { type: 'input_image', image_url: image.url };
}

function nativePart(part: JsonObject): JsonObject {
  if (part.type !== 'input_image' || typeof part.image_url !== 'string' || !part.image_url) return part;
  const image = urlImageForRequest(part.image_url);
  return image.placeholder ? { type: 'input_text', text: image.placeholder.text } : part;
}

export function nativeInputForRequest(
  items: ProviderRequest['messages'],
  onAltered?: (block?: unknown) => void,
): OpenAIResponsesInputItem[] {
  let changed = false;
  const out = (items as unknown[]).map((item) => {
    if (!isObject(item)) return item;
    const key = Array.isArray(item.content) ? 'content'
      : item.type === 'function_call_output' && Array.isArray(item.output) ? 'output' : null;
    if (!key) return item;
    const parts = nativeParts(item[key] as unknown[], onAltered);
    if (parts === item[key]) return item;
    changed = true;
    return { ...item, [key]: parts };
  });
  return (changed ? out : items) as OpenAIResponsesInputItem[];
}

function nativeParts(parts: unknown[], onAltered?: (part: unknown) => void): unknown[] {
  let changed = false;
  const decided = parts.map((part) => {
    if (!isObject(part)) return part;
    const next = nativePart(part);
    if (next !== part) {
      changed = true;
      onAltered?.(part);
    }
    return next;
  });
  return changed ? decided : parts;
}

/** `prompt_cache_breakpoint` came with GPT-5.6; an earlier model refuses it. */
export function takesCacheBreakpoints(model: string): boolean {
  const version = /^gpt-(\d+)(?:\.(\d+))?(?![\d.])/.exec(model);
  if (!version) return false;
  const major = Number(version[1]);
  return major > 5 || (major === 5 && Number(version[2] ?? 0) >= 6);
}

/** Take the formatter's `cache_control` off each item, which isn't a Responses field. */
export function withoutCacheMarkers<T>(items: T[]): T[] {
  if (!items.some((item) => isObject(item) && item.cache_control)) return items;
  return items.map((item) => {
    if (!isObject(item) || !item.cache_control) return item;
    const { cache_control: _marker, ...rest } = item;
    return rest as T;
  });
}

/**
 * Turn the formatter's `cache_control` on an item into the API's
 * `prompt_cache_breakpoint`. The API writes the latest three of these and its
 * own at the last message's end, so a fourth is written only where the two
 * coincide: with unmarked messages after it, the earliest one isn't.
 */
export function withCacheBreakpoints(items: OpenAIResponsesInputItem[]): OpenAIResponsesInputItem[] {
  const out = withoutCacheMarkers(items);
  if (out === items) return items;
  items.forEach((item, index) => { if (isObject(item) && item.cache_control) placeCacheBreakpoint(out, index); });
  return out;
}

const BREAKPOINT_PARTS = ['input_text', 'input_image', 'input_file', 'input_audio'];

/**
 * OpenAI honours a breakpoint on the content of a user, developer or system
 * message and of a tool output. It accepts one on an assistant message and
 * caches nothing there (gpt-5.6-sol, 2026-12-29), and reasoning and tool calls
 * have no content to carry it, so it goes on the last item up to `index` that
 * can hold it.
 */
function placeCacheBreakpoint(items: OpenAIResponsesInputItem[], index: number): void {
  for (let i = index; i >= 0; i--) {
    const item = items[i];
    if (!isObject(item)) continue;
    const isOutput = item.type === 'function_call_output' || item.type === 'custom_tool_call_output';
    if (!isOutput && ((item.type !== 'message' && item.type !== undefined) || item.role === 'assistant')) continue;
    const key = isOutput ? 'output' : 'content';
    const value = item[key];
    // To the cache, a string and a one-part array are the same prefix.
    const parts = typeof value === 'string' ? [{ type: 'input_text', text: value }] : value;
    if (!Array.isArray(parts)) continue;
    // One on an empty tool output turns caching off for the whole request, with no error.
    const holdsBreakpoint = (part: unknown) => isObject(part) && BREAKPOINT_PARTS.includes(asString(part.type))
      && !(part.type === 'input_text' && !part.text);
    let at = parts.length - 1;
    while (at >= 0 && !holdsBreakpoint(parts[at])) at--;
    if (at < 0) continue;
    if (!parts[at].prompt_cache_breakpoint) {
      const marked = [...parts];
      marked[at] = { ...parts[at], prompt_cache_breakpoint: { mode: 'explicit' } };
      items[i] = { ...item, [key]: marked };
    }
    return;
  }
}

function asString(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function isObject(value: unknown): value is JsonObject {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}
