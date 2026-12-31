import { inlineDataPlaceholder } from '../formatters/normalize-tool-pairs.js';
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

/** The tool-pair normalizer's note for a document, or a bare one where the block holds no inline bytes. */
export function responsesDocumentNote(block: DocumentContent): { type: 'input_text'; text: string } {
  return {
    type: 'input_text',
    text: inlineDataPlaceholder({ ...block }) ?? '[Document: unknown, not shown to you]',
  };
}

/** Told by its first bytes, as images are: a file the API refuses fails every later request too. */
export function isPdf({ source }: DocumentContent): boolean {
  return source?.type === 'base64' && typeof source.data === 'string' &&
    Buffer.from(source.data.slice(0, 64), 'base64').toString('latin1').startsWith('%PDF-');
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

/**
 * Put an `input_file` part in place of each PDF's note, newest first, while
 * `items` stays within the size membrane refuses a request over and its files
 * within OpenAI's limits. Returns the documents that stay notes. A PDF's text is
 * never serialized here: a history's PDFs together can be longer than a string
 * may be.
 */
export function attachPdfs(items: object[], documents: NotedDocument[], maxSizeBytes = Infinity): NotedDocument[] {
  const pdfs = documents.filter(({ block }) => isPdf(block));
  if (pdfs.length === 0) return documents;
  const attached = new Set<NotedDocument>();
  let room = requestByteCap() - serializedMessageBytes(items);
  let fileRoom = OPENAI_FILE_BYTES - inlineFileBytes(items);
  let noRoom = 0;
  for (const pdf of pdfs.reverse()) {
    const { block: { source, filename }, content, at } = pdf;
    // Decoded and encoded again, so line breaks or a URL-safe alphabet in the block's data don't reach the API.
    const bytes = Buffer.from(source.data, 'base64');
    if (bytes.length > maxSizeBytes) continue;
    // Half a surrogate pair, as a name cut inside an emoji has, isn't valid text for the request's JSON.
    const name = (typeof filename === 'string' && filename.trim().replace(/\p{Surrogate}/gu, '\uFFFD')) || 'document';
    const part = {
      type: 'input_file',
      filename: /\.pdf$/i.test(name) ? name : `${name}.pdf`,
      file_data: 'data:application/pdf;base64,',
    };
    const added = JSON.stringify(part).length + 4 * Math.ceil(bytes.length / 3) - JSON.stringify(content[at]).length;
    if (added > room || bytes.length > fileRoom || bytes.length >= OPENAI_FILE_BYTES) {
      noRoom++;
      continue;
    }
    content[at] = { ...part, file_data: part.file_data + bytes.toString('base64') };
    room -= added;
    fileRoom -= bytes.length;
    attached.add(pdf);
  }
  if (noRoom > 0) {
    console.warn(`[membrane] ${noRoom} PDF(s) left as notes: with them the input would pass the request byte cap or OpenAI's 50 MB limit on files`);
  }
  return documents.filter((document) => !attached.has(document));
}
