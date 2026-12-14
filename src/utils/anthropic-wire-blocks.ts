/**
 * The Anthropic Messages API refuses a block that carries a field it doesn't
 * define ("Extra inputs are not permitted"), and a block in a conversation's
 * history goes out with every later request, so one stray field gets each of
 * them refused (antra-tess/membrane#161).
 */

import { hasNonEmptyText, stripEmptyTextBlocks } from './empty-text.js';
import {
  ANTHROPIC_MANY_IMAGES, ANTHROPIC_MANY_IMAGES_MAX_SIDE, ANTHROPIC_MAX_IMAGE_BASE64, ANTHROPIC_MAX_IMAGE_SIDE,
  RASTER_IMAGE_TYPES, imageForRequest, urlImageForRequest, type ImageLimits,
} from './image-media.js';
import { convertMcpMedia, isSourcelessMedia } from './mcp-media.js';
import { isUnsignedThinking } from './thinking-carriers.js';

type Block = Record<string, unknown>;

/** The API's whole field list for each block type, as `@anthropic-ai/sdk`
 *  0.126's `*BlockParam` types give them and count_tokens takes them. The SDK
 *  this repository pins lacks some, such as an image's `transformations`. */
const FIELDS = new Map<unknown, readonly string[]>([
  ['text', ['type', 'text', 'cache_control', 'citations']],
  ['image', ['type', 'source', 'cache_control', 'transformations']],
  ['document', ['type', 'source', 'cache_control', 'citations', 'context', 'title']],
  ['tool_use', ['type', 'id', 'name', 'input', 'cache_control', 'caller', 'toolset_name']],
  ['tool_result', ['type', 'tool_use_id', 'cache_control', 'content', 'is_error', 'toolset_name']],
  ['thinking', ['type', 'thinking', 'signature']],
  ['redacted_thinking', ['type', 'data']],
]);

const NESTED_TEXT_FIELDS: readonly string[] = ['type', 'text'];
const NESTED_IMAGE_FIELDS: readonly string[] = ['type', 'source'];

const ERROR_IMAGE_NOTE =
  '[system: an image in this tool result was NOT shown to you — a tool error reaches this model as text only. You are not seeing this image.]';

/** "content cannot be empty if `is_error` is true" */
const EMPTY_ERROR_NOTE = '[system: this tool error carries no content this request can show.]';

const originalOfBuilt = new WeakMap<object, unknown>();

function isRecord(value: unknown): value is Block {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasNoWireForm(block: Block): boolean {
  return isSourcelessMedia(block) || isUnsignedThinking(block);
}

function pick(block: Block, fields: readonly string[], apiOrder: boolean): Block {
  const out: Block = {};
  for (const key of apiOrder ? fields : Object.keys(block)) {
    if (fields.includes(key) && Object.hasOwn(block, key)) out[key] = block[key];
  }
  return out;
}

interface Layout {
  apiOrder: boolean;
  imageMediaTypeLast: boolean;
  /** What a base64 image may be (default: ANTHROPIC_MAX_IMAGE_BASE64, ANTHROPIC_MAX_IMAGE_SIDE). */
  imageLimits?: ImageLimits;
}

const DEFAULT_IMAGE_LIMITS: ImageLimits = { maxBase64Length: ANTHROPIC_MAX_IMAGE_BASE64, maxSide: ANTHROPIC_MAX_IMAGE_SIDE };

/** The image blocks a built request sends, tool results' included, and its
 *  document blocks where the platform counts them too: past
 *  ANTHROPIC_MANY_IMAGES, every image takes the lower side limit. */
function wireMediaCount(messages: readonly unknown[], countDocuments: boolean): number {
  let count = 0;
  const visit = (blocks: unknown) => {
    if (!Array.isArray(blocks)) return;
    for (const block of blocks) {
      if (!isRecord(block)) continue;
      if (block.type === 'image' || (countDocuments && block.type === 'document')) count++;
      else if (block.type === 'tool_result') visit(block.content);
    }
  };
  for (const message of messages) if (isRecord(message)) visit(message.content);
  return count;
}

/** An image of a request past ANTHROPIC_MANY_IMAGES, as a note when it is
 *  over the lower side limit; the image itself otherwise. */
function withinManyImagesLimit(image: Block, limits: ImageLimits): Block {
  const source = image.source;
  if (!isRecord(source) || source.type !== 'base64') return image;
  const checked = imageForRequest(source.data, source.media_type, RASTER_IMAGE_TYPES, limits);
  if (!checked.placeholder) return image;
  return image.cache_control ? { ...checked.placeholder, cache_control: image.cache_control } : checked.placeholder;
}

function wireSource(source: Block, apiOrder: boolean, options: { label?: unknown; mediaTypeLast?: boolean } = {}): Block {
  if (source.type === 'url') return pick(source, ['type', 'url'], apiOrder);
  if (source.type !== 'base64') return source;
  const mediaType = options.label ?? source.media_type ?? source.mediaType;
  if (apiOrder) return { type: 'base64', ...(mediaType !== undefined ? { media_type: mediaType } : {}), data: source.data };
  const built = pick(source, options.mediaTypeLast ? ['type', 'data'] : ['type', 'media_type', 'data'], false);
  if (mediaType !== undefined) built.media_type = mediaType;
  return built;
}

function wireImage(block: Block, fields: readonly string[], onPlaceholder: () => void, layout: Layout): Block {
  const built = pick(block, fields, layout.apiOrder);
  const source = block.source as Block;
  const placeholder = (note: Block): Block => {
    onPlaceholder();
    return fields.includes('cache_control') && block.cache_control ? { ...note, cache_control: block.cache_control } : note;
  };
  if (source.type === 'url') {
    const image = urlImageForRequest(source.url as string, layout.imageLimits ?? DEFAULT_IMAGE_LIMITS);
    if (image.placeholder) return placeholder(image.placeholder);
    built.source = image.data
      ? { type: 'base64', media_type: image.mediaType, data: image.data }
      : wireSource(source, layout.apiOrder);
    return built;
  }
  if (source.type !== 'base64') return built;
  const image = imageForRequest(source.data, source.media_type ?? source.mediaType, RASTER_IMAGE_TYPES, layout.imageLimits ?? DEFAULT_IMAGE_LIMITS);
  if (image.placeholder) return placeholder(image.placeholder);
  built.source = wireSource(source, layout.apiOrder, { label: image.mediaType, mediaTypeLast: layout.imageMediaTypeLast });
  return built;
}

function wireDocument(block: Block, layout: Layout): Block {
  const built = pick(block, FIELDS.get('document')!, layout.apiOrder);
  const source = block.source as Block;
  built.source = wireSource(source, layout.apiOrder);
  if (built.title === undefined && typeof block.filename === 'string' && block.filename !== '') {
    built.title = block.filename;
  }
  return built;
}

function isNestedImage(block: Block): boolean {
  const source = block.source as Block | undefined;
  return block.type === 'image' && isRecord(source) && (source.type === 'base64' || source.type === 'url');
}

function toolResultContent(content: readonly unknown[], result: { is_error?: unknown }, onAltered: () => void, layout: Layout): unknown[] {
  const error = result.is_error === true;
  const built: Block[] = [];
  for (const item of stripEmptyTextBlocks(content, () => onAltered())) {
    if (!isRecord(item) || hasNoWireForm(item)) {
      onAltered();
      continue;
    }
    if (item.type === 'text') {
      built.push(pick(item, NESTED_TEXT_FIELDS, layout.apiOrder));
      continue;
    }
    if (isNestedImage(item)) {
      const image = wireImage(item, NESTED_IMAGE_FIELDS, onAltered, layout);
      if (error && image.type === 'image') {
        onAltered();
        built.push({ type: 'text', text: ERROR_IMAGE_NOTE });
      } else {
        built.push(image);
      }
      continue;
    }
    onAltered();
  }
  if (!error || built.length > 0) return built;
  onAltered();
  return [{ type: 'text', text: EMPTY_ERROR_NOTE }];
}

function withoutEmptyError(content: unknown, result: { is_error?: unknown }): unknown {
  if (result.is_error !== true || (content !== undefined && content !== null && content !== '')) return content;
  return [{ type: 'text', text: EMPTY_ERROR_NOTE }];
}

export function sentOnTheWire(block: unknown): boolean {
  const [converted] = convertMcpMedia([block]);
  if (!isRecord(converted) || hasNoWireForm(converted)) return false;
  return converted.type !== 'text' || hasNonEmptyText(converted.text);
}

export function anthropicToolResultContent(content: unknown, result: { is_error?: unknown } = {}): unknown {
  if (!Array.isArray(content)) return withoutEmptyError(content, result);
  return toolResultContent(content, result, () => {}, { apiOrder: true, imageMediaTypeLast: false });
}

export function blockBuiltFrom(block: unknown): unknown {
  return isRecord(block) && originalOfBuilt.has(block) ? originalOfBuilt.get(block) : block;
}

export function anthropicWireMessages(
  messages: readonly unknown[],
  options: {
    onContentAltered?: (block?: unknown) => void;
    finish?: (block: Block, report: () => void) => Block;
    nestedInApiOrder?: boolean;
    imageMediaTypeLast?: boolean;
    maxImageBase64?: number;
    /** The platform counts document blocks toward ANTHROPIC_MANY_IMAGES
     *  (Amazon Bedrock, Google Cloud); the Claude API counts images only. */
    countDocuments?: boolean;
  } = {},
): unknown[] {
  const imageLimits: ImageLimits = { maxBase64Length: options.maxImageBase64 ?? ANTHROPIC_MAX_IMAGE_BASE64, maxSide: ANTHROPIC_MAX_IMAGE_SIDE };
  const top: Layout = { apiOrder: false, imageMediaTypeLast: options.imageMediaTypeLast === true, imageLimits };
  const nested: Layout = { ...top, apiOrder: options.nestedInApiOrder === true };
  const built = buildWireMessages(messages, options, top, nested);
  // The many-images limit counts what the request sends, so it is applied to
  // the built request: images already replaced or dropped don't count.
  const countDocuments = options.countDocuments === true;
  if (wireMediaCount(built, countDocuments) <= ANTHROPIC_MANY_IMAGES) return built;
  const many: ImageLimits = {
    maxSide: ANTHROPIC_MANY_IMAGES_MAX_SIDE,
    sideReason: `(a request with more than ${ANTHROPIC_MANY_IMAGES} ${countDocuments ? 'image and document blocks' : 'images'} takes ${ANTHROPIC_MANY_IMAGES_MAX_SIDE})`,
  };
  return built.map((message) => {
    if (!isRecord(message) || !Array.isArray(message.content)) return message;
    return {
      ...message,
      content: (message.content as Block[]).map((block) => {
        const original = blockBuiltFrom(block);
        let capped = block;
        if (block.type === 'image') {
          capped = withinManyImagesLimit(block, many);
        } else if (block.type === 'tool_result' && Array.isArray(block.content)) {
          const content = (block.content as Block[]).map((item) => (isRecord(item) && item.type === 'image' ? withinManyImagesLimit(item, many) : item));
          if (content.some((item, i) => item !== (block.content as Block[])[i])) capped = { ...block, content };
        }
        if (capped === block) return block;
        options.onContentAltered?.(original);
        originalOfBuilt.set(capped, original);
        return capped;
      }),
    };
  });
}

function buildWireMessages(
  messages: readonly unknown[],
  options: { onContentAltered?: (block?: unknown) => void; finish?: (block: Block, report: () => void) => Block },
  top: Layout,
  nested: Layout,
): unknown[] {
  return messages.map((message) => {
    if (!isRecord(message) || !Array.isArray(message.content)) return message;
    const converted = convertMcpMedia(message.content as unknown[]);
    return {
      ...message,
      content: (message.content as unknown[]).flatMap((original, index) => {
        const block = converted[index];
        const report = () => options.onContentAltered?.(original);
        if (!isRecord(block) || hasNoWireForm(block)) {
          report();
          return [];
        }
        const built = wireBlock(block, report, top, nested);
        const done = options.finish ? options.finish(built, report) : built;
        if (done !== original) originalOfBuilt.set(done, original);
        return [done];
      }),
    };
  });
}

function wireBlock(block: Block, report: () => void, top: Layout, nested: Layout): Block {
  if (block.type === 'image') return wireImage(block, FIELDS.get('image')!, report, top);
  if (block.type === 'document') return wireDocument(block, top);
  if (block.type === 'tool_result') {
    const built = pick(block, FIELDS.get('tool_result')!, false);
    if (!Array.isArray(block.content)) {
      const content = withoutEmptyError(block.content, built);
      if (content !== block.content) {
        built.content = content;
        report();
      }
      return built;
    }
    let altered = false;
    built.content = toolResultContent(block.content, built, () => { altered = true; }, nested);
    if (altered) report();
    return built;
  }
  const fields = FIELDS.get(block.type);
  return fields ? pick(block, fields, false) : block;
}
