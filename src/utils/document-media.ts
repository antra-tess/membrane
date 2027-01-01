import { createHash } from 'node:crypto';
import { inlineDataPlaceholder } from '../formatters/normalize-tool-pairs.js';
import type { BuildOptions } from '../formatters/types.js';
import type { DocumentContent } from '../types/content.js';
import { requestByteCap, serializedMessageBytes } from './image-media.js';

/** A document that stands as a note at `content[at]`, from message `index` of the build.
 *  `content` is the item's own array, which a copy made for a cache marker shares. */
export interface NotedDocument {
  block: DocumentContent;
  content: unknown[];
  at: number;
  index: number;
}

/** The block's filename as the request can carry it, or '' where it has none. */
function nameOf({ filename }: DocumentContent): string {
  // Half a surrogate pair, as a name cut inside an emoji has, isn't valid text for the request's JSON.
  return typeof filename === 'string' ? filename.replace(/\p{Cc}+/gu, ' ').trim().replace(/\p{Surrogate}/gu, '\uFFFD') : '';
}

/** The tool-pair normalizer's note for a document, or a bare one where the block holds no inline bytes, with its filename. */
export function responsesDocumentNote(block: DocumentContent): { type: 'input_text'; text: string } {
  const note = inlineDataPlaceholder({ ...block }) ?? '[Document: unknown, not shown to you]';
  const name = nameOf(block);
  return { type: 'input_text', text: name ? note.replace('[Document:', () => `[Document ${name}:`) : note };
}

/** Told by its first bytes, as images are: a file the API refuses fails every later request too. */
export function isPdf({ source }: DocumentContent): boolean {
  return source?.type === 'base64' && typeof source.data === 'string' &&
    // Node's base64 decoder skips leading whitespace, which would use up the window.
    Buffer.from(source.data.trimStart().slice(0, 64), 'base64').toString('latin1').startsWith('%PDF-');
}

/** OpenAI's file-input guide: each file must be under 50 MB, and a request's files
 *  at most 50 MB together. It doesn't say which MB, so this is the smaller one, or
 *  whether base64 counts, so files are counted decoded. */
const OPENAI_FILE_BYTES = 50_000_000;

/** The bytes of the files that native items carry inline, in a message or a tool output. */
function inlineFileBytes(items: object[]): number {
  let bytes = 0;
  for (const item of items as Array<{ content?: unknown; output?: unknown } | null>) {
    for (const part of [item?.content, item?.output].flat() as Array<{ type?: unknown; file_data?: unknown } | null | undefined>) {
      if (part?.type !== 'input_file' || typeof part.file_data !== 'string') continue;
      bytes += Buffer.from(part.file_data.slice(part.file_data.indexOf(',') + 1), 'base64').length;
    }
  }
  return bytes;
}

/** The PDFs already warned of, by their length and last bytes: each build decides again, and a host may make new blocks for it. */
const warnedOf = new Set<string>();

/**
 * Put an `input_file` part in place of each PDF's note, newest first, while
 * `items` stays within the size membrane refuses a request over and its files
 * within OpenAI's limits. Returns the documents that stay notes. A PDF's text is
 * never serialized here: a history's PDFs together can be longer than a string
 * may be.
 *
 * It ends at the first PDF there is no room for, and one that `accept` turns
 * down keeps its room. So as a history grows, a PDF goes from file to note and
 * not back, which would break the prompt cache again. Only a PDF that can never
 * go is passed over: one too large for any request, or one in `refused`.
 */
export function attachPdfs(
  items: object[],
  documents: NotedDocument[],
  { maxSizeBytes = Infinity, refused, accept }: NonNullable<BuildOptions['inputFiles']>,
): NotedDocument[] {
  const pdfs = documents.filter(({ block }) => isPdf(block));
  if (pdfs.length === 0) return documents;
  const attached = new Set<NotedDocument>();
  const cap = requestByteCap();
  let room = cap - serializedMessageBytes(items);
  let fileRoom = OPENAI_FILE_BYTES - inlineFileBytes(items);
  let full = false;
  const warnedBefore = warnedOf.size;
  for (const pdf of pdfs.reverse()) {
    const { block, content, at } = pdf;
    // Decoded and encoded again, so line breaks or a URL-safe alphabet in the block's data don't reach the API.
    const bytes = Buffer.from(block.source.data, 'base64');
    if (bytes.length > maxSizeBytes) continue;
    const digest = !full && (refused?.size || accept) ? createHash('sha256').update(bytes).digest('hex') : undefined;
    if (digest && refused?.has(digest)) continue;
    const name = nameOf(block) || 'document';
    const part = {
      type: 'input_file',
      filename: /\.pdf$/i.test(name) ? name : `${name}.pdf`,
      file_data: 'data:application/pdf;base64,',
    };
    const added = JSON.stringify(part).length + 4 * Math.ceil(bytes.length / 3) - JSON.stringify(content[at]).length;
    const tooLarge = added > cap || bytes.length >= OPENAI_FILE_BYTES;
    full ||= !tooLarge && (added > room || bytes.length > fileRoom);
    if (tooLarge || full) {
      warnedOf.add(`${bytes.length}:${bytes.subarray(-64).toString('latin1')}`);
      continue;
    }
    room -= added;
    fileRoom -= bytes.length;
    if (accept && !accept(digest!)) continue;
    content[at] = { ...part, file_data: part.file_data + bytes.toString('base64') };
    attached.add(pdf);
  }
  if (warnedOf.size > warnedBefore) {
    console.warn(`[membrane] ${warnedOf.size - warnedBefore} PDF(s) now go as notes: with them the input would pass the request byte cap or OpenAI's 50 MB limit on files`);
  }
  return documents.filter((document) => !attached.has(document));
}
