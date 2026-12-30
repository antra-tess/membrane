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
function isPdf({ block: { source } }: NotedDocument): boolean {
  return source?.type === 'base64' && typeof source.data === 'string' &&
    Buffer.from(source.data.trimStart().slice(0, 8), 'base64').toString('latin1').startsWith('%PDF-');
}

/**
 * Put an `input_file` part in place of each PDF's note, newest first, while
 * `items` stays within the size membrane refuses a request over. Returns the
 * documents that stay notes. A PDF's text is never serialized here: a history's
 * PDFs together can be longer than a string may be.
 */
export function attachPdfs(items: object[], documents: NotedDocument[], maxSizeBytes = Infinity): NotedDocument[] {
  const pdfs = documents.filter(isPdf);
  if (pdfs.length === 0) return documents;
  const attached = new Set<NotedDocument>();
  let room = requestByteCap() - serializedMessageBytes(items);
  let noRoom = 0;
  for (const pdf of pdfs.reverse()) {
    const { block: { source, filename }, content, at } = pdf;
    if (source.data.length > room) {
      noRoom++;
      continue;
    }
    const bytes = Buffer.from(source.data, 'base64');
    if (bytes.length > maxSizeBytes) continue;
    const name = typeof filename === 'string' && filename.trim() ? filename : 'document';
    const part = { type: 'input_file', filename: /\.pdf$/i.test(name) ? name : `${name}.pdf`, file_data: '' };
    // Encoded again, so line breaks or a URL-safe alphabet in the block's data don't reach the API.
    const fileData = `data:application/pdf;base64,${bytes.toString('base64')}`;
    const added = JSON.stringify(part).length + fileData.length - JSON.stringify(content[at]).length;
    if (added > room) {
      noRoom++;
      continue;
    }
    content[at] = { ...part, file_data: fileData };
    room -= added;
    attached.add(pdf);
  }
  if (noRoom > 0) console.warn(`[membrane] ${noRoom} PDF(s) left as notes: with them the input would pass the request byte cap`);
  return documents.filter((document) => !attached.has(document));
}
