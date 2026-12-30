import { inlineDataPlaceholder } from '../formatters/normalize-tool-pairs.js';
import { requestByteCap, serializedMessageBytes } from './image-media.js';

export type ResponsesFilePart = { type: 'input_file'; filename: string; file_data: string };
export type ResponsesNotePart = { type: 'input_text'; text: string };

const PDF_DATA_URL = 'data:application/pdf;base64,';

/** PDF readers accept a file whose `%PDF-` header starts within its first 1024 bytes. */
const PDF_HEADER_BYTES = 1024;

type JsonObject = Record<string, unknown>;

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function declaredType(source: unknown): string {
  if (!isObject(source)) return '';
  return [source.mediaType, source.media_type].find((type): type is string => typeof type === 'string') ?? '';
}

/** The note the tool-pair normalizer writes for a document, without a size where the block holds no data. */
export function responsesDocumentNote(block: object): ResponsesNotePart {
  const document: JsonObject = { ...block, type: 'document' };
  return {
    type: 'input_text',
    text: inlineDataPlaceholder(document) ?? `[Document: ${declaredType(document.source) || 'unknown'}, not shown to you]`,
  };
}

function isPdf(data: string): boolean {
  const head = data.slice(0, Math.ceil(PDF_HEADER_BYTES / 3) * 4);
  return Buffer.from(head, 'base64').toString('latin1').includes('%PDF-');
}

/**
 * A document block as OpenAI Responses input: a base64 PDF as an `input_file`,
 * anything else as a note. A file labelled a PDF that has no PDF header is noted
 * too, since a part the API refuses would fail every later request holding it.
 */
export function responsesDocumentPart(block: object): ResponsesFilePart | ResponsesNotePart {
  const { source, filename } = block as { source?: unknown; filename?: unknown };
  const data = isObject(source) && source.type === 'base64' ? source.data : undefined;
  const labelledPdf = declaredType(source).split(';')[0]!.trim().toLowerCase() === 'application/pdf';
  if (typeof data !== 'string' || !labelledPdf || !isPdf(data)) return responsesDocumentNote(block);
  const name = typeof filename === 'string' && filename.trim() ? filename : 'document';
  return {
    type: 'input_file',
    filename: /\.pdf$/i.test(name) ? name : `${name}.pdf`,
    file_data: `${PDF_DATA_URL}${data}`,
  };
}

/** The note for an `input_file` part holding an inline PDF; undefined for any other part. */
function inlinePdfNote(part: unknown): ResponsesNotePart | undefined {
  if (!isObject(part) || part.type !== 'input_file') return undefined;
  if (typeof part.file_data !== 'string' || part.file_data.slice(0, PDF_DATA_URL.length).toLowerCase() !== PDF_DATA_URL) return undefined;
  return responsesDocumentNote({ data: part.file_data.slice(PDF_DATA_URL.length), mimeType: 'application/pdf' });
}

/** Every inline PDF in a message as a note, for an endpoint not known to take `input_file`. */
export function withoutInlinePdfs<T>(items: T[], onAltered?: (part: unknown) => void): T[] {
  return items.map((item) => {
    if (!isObject(item) || !Array.isArray(item.content)) return item;
    let changed = false;
    const content = item.content.map((part) => {
      const note = inlinePdfNote(part);
      if (!note) return part;
      changed = true;
      onAltered?.(part);
      return note;
    });
    return changed ? { ...item, content } : item;
  });
}

/**
 * Put a note in place of the oldest inline PDFs in `contents`, content arrays
 * of `items` in their order, until `items` fits membrane's request byte cap. A
 * request over the cap is refused, and so would be every later one with the
 * PDF in its history.
 */
export function fitInlinePdfs(items: object[], contents: unknown[][], onAltered: (part: unknown) => void): void {
  if (!contents.some((content) => content.some((part) => isObject(part) && part.type === 'input_file'))) return;
  let over = serializedMessageBytes(items) - requestByteCap();
  let noted = 0;
  for (const content of contents) {
    for (const [at, part] of content.entries()) {
      const note = over > 0 ? inlinePdfNote(part) : undefined;
      if (!note) continue;
      content[at] = note;
      over -= JSON.stringify(part).length - JSON.stringify(note).length;
      noted++;
      onAltered(part);
    }
  }
  if (noted > 0) console.warn(`[membrane] ${noted} PDF(s) sent as a note, oldest first, to fit the request byte cap`);
}
