import { createHash } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import type { BuildOptions } from '../../src/formatters/types.js';
import { OpenAIResponsesAPIAdapter, type OpenAIResponsesAPIAdapterConfig } from '../../src/providers/openai-responses-api.js';
import type { MembraneConfig, NormalizedMessage, ProviderAdapter, RoundReport } from '../../src/types/index.js';
import { FidelityNotes } from '../../src/utils/fidelity.js';

/** A one-page PDF that a reader opens, brought to `size` bytes by a comment before its last lines. */
function pdf(size = 1000): string {
  const drawing = 'BT /F1 24 Tf 20 40 Td (Hello) Tj ET';
  const objects = [
    '<</Type/Catalog/Pages 2 0 R>>',
    '<</Type/Pages/Kids[3 0 R]/Count 1>>',
    '<</Type/Page/Parent 2 0 R/MediaBox[0 0 99 99]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>',
    `<</Length ${drawing.length}>>stream\n${drawing}\nendstream`,
    '<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>',
  ];
  let body = '%PDF-1.4\n';
  let xref = 'xref\n0 6\n0000000000 65535 f \n';
  objects.forEach((object, i) => {
    xref += `${String(body.length).padStart(10, '0')} 00000 n \n`;
    body += `${i + 1} 0 obj${object}endobj\n`;
  });
  const start = `${body}${xref}trailer<</Size 6/Root 1 0 R>>\n%`;
  const end = `\nstartxref\n${body.length}\n%%EOF\n`;
  return Buffer.from(start.padEnd(size - end.length, ' ') + end).toString('base64');
}
const wrapped = (data: string, width: number) => `\r\n${data.replace(new RegExp(`.{${width}}`, 'g'), '$&\r\n')}`;
const dataUrl = (data: string) => `data:application/pdf;base64,${data}`;
const file = (data = pdf(), filename = 'document.pdf') => ({ type: 'input_file', filename, file_data: dataUrl(data) });
const note = (kb = 1, type = 'application/pdf', name = '') =>
  ({ type: 'input_text', text: `[Document${name && ` ${name}`}: ${type}, ~${kb}KB, not shown to you]` });
const text = (value: string) => ({ type: 'text', text: value });
const document = (data = pdf(), mediaType = 'application/pdf', extra: object = {}) =>
  ({ type: 'document', source: { type: 'base64', data, mediaType }, ...extra });
const from = (participant: string, ...content: unknown[]) => ({ participant, content }) as NormalizedMessage;

function build(messages: NormalizedMessage[], options: Partial<BuildOptions> = { inputFiles: {} }) {
  const fidelity = new FidelityNotes();
  const items = new OpenAIResponsesFormatter()
    .buildMessages(messages, { participantMode: 'multiuser', assistantParticipant: 'Agent', fidelity, ...options }).messages as any[];
  return { items, parts: items.flatMap((item) => item?.content ?? []), altered: [...fidelity.altered] };
}

beforeEach(() => { vi.spyOn(console, 'warn').mockImplementation(() => {}); });
afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe('a document in a user message, built by OpenAIResponsesFormatter', () => {
  it('a PDF goes as input_file, in its place among the other parts', () => {
    const { items, altered } = build([from('User', text('read this'), document(pdf(), 'application/pdf', { filename: 'plan.pdf' }), text('please'))]);
    expect(items).toEqual([{ type: 'message', role: 'user', content: [
      { type: 'input_text', text: 'read this' }, file(pdf(), 'plan.pdf'), { type: 'input_text', text: 'please' },
    ] }]);
    expect(altered).toEqual([]);
  });

  it('a PDF goes as a note where the endpoint is not known to take files', () => {
    const { parts, altered } = build([from('User', text('hi')), from('User', document())], {});
    expect(parts[1]).toEqual(note());
    expect(altered).toEqual([1]);
  });

  it.each([
    [undefined, 'document.pdf'],
    [' ', 'document.pdf'],
    ['Report', 'Report.pdf'],
    ['Report.PDF', 'Report.PDF'],
    ['Report.pdf ', 'Report.pdf'],
    ['cut \ud83d', 'cut \ufffd.pdf'],
    ['two\r\nlines.pdf', 'two lines.pdf'],
  ])('filename %j is sent as %s', (filename, sent) => {
    expect(build([from('User', document(pdf(), 'application/pdf', { filename }))]).parts).toEqual([file(pdf(), sent)]);
  });

  it.each([
    ['plan.pdf', 'plan.pdf'],
    [' $& notes ', '$& notes'],
    ['cut \ud83d', 'cut \ufffd'],
    ['two\r\nlines.pdf', 'two lines.pdf'],
    [' ', ''],
  ])('a note names the file %j', (filename, named) => {
    expect(build([from('User', document(pdf(), 'application/pdf', { filename }))], {}).parts).toEqual([note(1, 'application/pdf', named)]);
  });

  it.each([
    ['with top-level data and mimeType', { type: 'document', data: pdf(), mimeType: 'application/pdf' }],
    ['with another label', document(pdf(), 'application/octet-stream')],
    ['with line breaks in its base64', document(wrapped(pdf(), 76))],
    ['with a line break in its first bytes', document(wrapped(pdf(), 4))],
    ['with a long run of spaces before its base64', document(' '.repeat(100) + pdf())],
  ])('a PDF %s goes the same way', (_name, block) => {
    expect(build([from('User', block)]).parts).toEqual([file()]);
  });

  it.each([
    ['another type', document(Buffer.alloc(3072).toString('base64'), 'application/zip'), note(3, 'application/zip')],
    ['a PDF label on data that is no PDF', document(Buffer.from('plain text').toString('base64')), note(0)],
    ['a PDF with no data', document(''), note(0)],
    ['no source at all', { type: 'document' }, { type: 'input_text', text: '[Document: unknown, not shown to you]' }],
  ])('%s goes as a note, and its message is reported altered', (_name, block, sent) => {
    const { parts, altered } = build([from('User', text('hi')), from('User', block)]);
    expect(parts[1]).toEqual(sent);
    expect(altered).toEqual([1]);
  });

  it("the assistant's own document is left out and reported, as its images are", () => {
    const { parts, altered } = build([from('Agent', text('here'), document())]);
    expect(parts).toEqual([{ type: 'output_text', text: 'here' }]);
    expect(altered).toEqual([0]);
  });

  it('a PDF in a message with a cacheBreakpoint goes as a file, and the item keeps its marker', () => {
    const { items } = build([{ ...from('User', document()), cacheBreakpoint: true }]);
    expect(items).toEqual([{ type: 'message', role: 'user', content: [file()], cache_control: { type: 'ephemeral' } }]);
  });

  it('a PDF over maxSizeBytes goes as a note', () => {
    const { parts, altered } = build([from('User', document(pdf(1000))), from('User', document(pdf(1001)))], { inputFiles: { maxSizeBytes: 1000 } });
    expect(parts).toEqual([file(pdf(1000)), note()]);
    expect(altered).toEqual([1]);
  });

  it('a native item that is not an object passes through beside a PDF', () => {
    const odd = { ...from('User', text('')), metadata: { openaiResponsesItems: [null] } } as NormalizedMessage;
    expect(build([odd, from('User', document())]).items).toEqual([null, { type: 'message', role: 'user', content: [file()] }]);
  });
});

describe('PDFs and the request byte cap', () => {
  it.each([
    ['', pdf(3000)],
    [' with line breaks in its base64', wrapped(pdf(3000), 76)],
  ])('a PDF%s is sent when the input with it is exactly at the cap, and noted one over', (_name, data) => {
    const messages = [from('User', text('"read"'), document(data, 'application/pdf', { filename: 'a "b".pdf' }))];
    const full = JSON.stringify(build(messages).items).length;
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(full));
    expect(build(messages).parts[1].type).toBe('input_file');
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(full - 1));
    expect(build(messages).parts[1]).toEqual(note(3, 'application/pdf', 'a "b".pdf'));
  });

  it('the warning for a PDF without room comes once, not with every build', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '10000');
    const messages = (...sizes: number[]) => sizes.map((size) => from('User', document(pdf(size))));
    vi.mocked(console.warn).mockClear();
    for (let i = 0; i < 3; i++) build(messages(8101, 8102));
    expect(vi.mocked(console.warn).mock.calls).toEqual([[expect.stringContaining('2 PDF(s)')]]);
    build(messages(8101, 8102, 8103));
    expect(console.warn).toHaveBeenCalledTimes(2);
  });

  it('the newest PDFs that fit are sent, and one too large for any request costs the others nothing', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '10000');
    const { parts, altered } = build([3000, 3001, 3002, 9000].map((bytes) => from('User', document(pdf(bytes)))));
    expect(parts).toEqual([note(3), file(pdf(3001)), file(pdf(3002)), note(9)]);
    expect(altered.sort()).toEqual([0, 3]);
  });

  it('a history whose PDFs together pass the cap many times is never serialized whole', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '20000');
    const messages = Array.from({ length: 40 }, () => from('User', document(pdf(9000))));
    const stringify = vi.spyOn(JSON, 'stringify');
    const { parts } = build(messages);
    const longest = Math.max(...stringify.mock.results.map(({ value }) => String(value).length));
    stringify.mockRestore();
    expect(parts.filter((part) => part.type === 'input_file')).toHaveLength(1);
    expect(longest).toBeLessThanOrEqual(20000);
  });
});

describe("PDFs and OpenAI's 50 MB of files, with the request byte cap raised", () => {
  const MB = 1_000_000;
  const kinds = (messages: NormalizedMessage[]) => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(1000 * MB));
    const { parts, altered } = build(messages);
    return { kinds: parts.map((part) => part.type), altered: altered.sort() };
  };

  it('a file under the limit is sent, and one at it is noted', () => {
    expect(kinds([from('User', document(pdf(50 * MB - 1)))])).toEqual({ kinds: ['input_file'], altered: [] });
    expect(kinds([from('User', document(pdf(50 * MB)))])).toEqual({ kinds: ['input_text'], altered: [0] });
  });

  it('files are sent from the newest back to the first that does not fit, and older ones are noted', () => {
    const history = [1 * MB, 10 * MB + 1, 20 * MB, 20 * MB].map((bytes) => from('User', document(pdf(bytes))));
    const sent = ['input_text', 'input_text', 'input_file', 'input_file'];
    expect(kinds(history)).toEqual({ kinds: sent, altered: [0, 1] });
    expect(kinds([...history, from('User', text('continue'))])).toEqual({ kinds: [...sent, 'input_text'], altered: [0, 1] });
  });

  it('as a history grows, a file can become a note, and a note stays one', () => {
    const history = [15, 30, 10, 25, 60, 5, 20, 1].map((size) => from('User', document(pdf(size * MB))));
    const turns = history.map((_, i) => kinds(history.slice(0, i + 1)).kinds.map((kind) => (kind === 'input_file' ? 'F' : '-')).join(''));
    expect(turns).toEqual(['F', 'FF', '-FF', '--FF', '--FF-', '--FF-F', '---F-FF', '-----FFF']);
  });

  it('a file that `accept` turns down keeps its room, so no older note becomes a file', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(1000 * MB));
    const messages = [30, 30, 1].map((size) => from('User', document(pdf(size * MB))));
    const [large, small] = [30, 1].map((size) => createHash('sha256').update(Buffer.from(pdf(size * MB), 'base64')).digest('hex'));
    const accept = vi.fn((digest: string) => digest === small);
    const { parts, altered } = build(messages, { inputFiles: { accept } });
    expect(parts.map((part) => part.type)).toEqual(['input_text', 'input_text', 'input_file']);
    expect(accept.mock.calls).toEqual([[small], [large]]);
    expect(altered.sort()).toEqual([0, 1]);
  });

  it('a file in `refused` is a note and takes no room', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(1000 * MB));
    const [older, bad] = [pdf(30 * MB), pdf(31 * MB)];
    const refused = new Set([createHash('sha256').update(Buffer.from(bad, 'base64')).digest('hex')]);
    const messages = [from('User', document(older)), from('User', document(bad))];
    expect(build(messages).parts.map((part) => part.type)).toEqual(['input_text', 'input_file']);
    expect(build(messages, { inputFiles: { refused } }).parts.map((part) => part.type)).toEqual(['input_file', 'input_text']);
  });

  it('the inline files of native items count, and go as given', () => {
    const inMessage = { type: 'message', role: 'user', content: [file(pdf(20 * MB)), { type: 'input_file', file_id: 'file-1' }] };
    const call = { type: 'function_call', call_id: 'c', name: 'fetch', arguments: '{}' };
    const inOutput = { type: 'function_call_output', call_id: 'c', output: [file(pdf(20 * MB))] };
    const native = { ...from('User', text('')), metadata: { openaiResponsesItems: [inMessage, call, inOutput] } } as NormalizedMessage;
    const messages = [native, from('User', document(pdf(10 * MB)))];
    expect(kinds(messages)).toEqual({ kinds: ['input_file', 'input_file', 'input_file'], altered: [] });
    expect(kinds([native, from('User', document(pdf(10 * MB + 1)))])).toEqual({ kinds: ['input_file', 'input_file', 'input_text'], altered: [1] });
    const { items } = build(messages);
    expect(items[0] === inMessage && items[2] === inOutput).toBe(true);
  });
});

describe('PDFs beside a tool output left out because its call isn\'t in the input', () => {
  const leftOut = (data: string, cacheBreakpoint = false) => ({
    ...from('User', text('')), cacheBreakpoint,
    metadata: { openaiResponsesItems: [{ type: 'function_call_output', call_id: 'gone', output: [file(data)] }] },
  }) as NormalizedMessage;

  it("its inline file takes none of OpenAI's 50 MB", () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '1000000000');
    const { items, altered } = build([leftOut(pdf(45_000_000)), from('User', document(pdf(10_000_000)))]);
    expect(items.map((item) => item.content.map((part: any) => part.type))).toEqual([['input_file']]);
    expect(altered).toEqual([0]);
  });

  it('it takes none of the request byte cap', () => {
    const only = [from('User', document(pdf(3000)))];
    const { items } = build(only);
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(JSON.stringify(items).length));
    expect(items[0].content).toEqual([file(pdf(3000))]);
    expect(build([leftOut(pdf(3000)), ...only]).items).toEqual(items);
  });

  it('its cacheBreakpoint goes to the PDF\'s message before it, which still gets its file', () => {
    const { items, altered } = build([from('User', document()), leftOut(pdf(), true), from('User', text('next'))]);
    expect(items).toEqual([
      { type: 'message', role: 'user', content: [file()], cache_control: { type: 'ephemeral' } },
      { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'next' }] },
    ]);
    expect(altered).toEqual([1]);
  });

  it('a document beside it in one message keeps its note', () => {
    const orphan = { type: 'tool_result', toolUseId: 'gone', content: 'zz-gone' };
    const { items, altered } = build([from('User', orphan, document(), orphan)], {});
    expect(items).toEqual([{ type: 'message', role: 'user', content: [note()] }]);
    expect(altered).toEqual([0]);
  });
});

describe('a document in a user message, sent by Membrane', () => {
  const api = (config: OpenAIResponsesAPIAdapterConfig = {}) => new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test', ...config });
  const subscription = (baseURL?: string, acceptsInputFiles?: boolean) =>
    new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: async () => ({ token: 'test' }), baseURL, acceptsInputFiles });

  async function send(adapter: ProviderAdapter, messages: NormalizedMessage[], config: MembraneConfig = {}) {
    let body: any;
    const response = {
      id: 'r', model: 'gpt-5.4', status: 'completed',
      output: [{ type: 'message', id: 'm', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }],
      usage: { input_tokens: 5, output_tokens: 1, total_tokens: 6 },
    };
    vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init: RequestInit) => {
      body = JSON.parse(String(init.body));
      return new Response(`data: ${JSON.stringify({ type: 'response.completed', response })}\n\n`, { headers: { 'content-type': 'text/event-stream' } });
    }));
    const membrane = new Membrane(adapter, { formatter: new OpenAIResponsesFormatter(), assistantParticipant: 'Agent', ...config });
    let round: RoundReport | undefined;
    for await (const event of membrane.streamYielding({ messages, config: { model: 'gpt-5.4', maxTokens: 64 } })) {
      if (event.type === 'usage' && event.round) round = event.round;
      if (event.type === 'error') throw event.error;
    }
    return { input: body.input, round };
  }

  it.each([
    ["OpenAI's API", () => api({ baseURL: 'https://api.openai.com/v1/' }), true],
    ["OpenAI's API with its port", () => api({ baseURL: 'https://api.openai.com:443/v1' }), true],
    ["OpenAI's API on another port", () => api({ baseURL: 'https://api.openai.com:4430/v1' }), false],
    ["OpenAI's regional API", () => api({ baseURL: 'https://eu.api.openai.com/v1' }), true],
    ["OpenAI's API, turned off", () => api({ acceptsInputFiles: false }), false],
    ['another endpoint', () => api({ baseURL: 'http://localhost:11434/v1' }), false],
    ["a host that only starts like OpenAI's", () => api({ baseURL: 'https://api.openai.com.example.net/v1' }), false],
    ['another endpoint, turned on', () => api({ baseURL: 'http://localhost:11434/v1', acceptsInputFiles: true }), true],
    ['a ChatGPT subscription', () => subscription(), true],
    ['a ChatGPT subscription, its endpoint given', () => subscription('https://chatgpt.com/backend-api/codex/'), true],
    ['a ChatGPT subscription, turned off', () => subscription(undefined, false), false],
    ['a ChatGPT subscription on another path', () => subscription('https://chatgpt.com/backend-api/other'), false],
    ["a ChatGPT subscription on a host that only ends like ChatGPT's", () => subscription('https://notchatgpt.com/backend-api/codex'), false],
    ["the subscription's endpoint in API mode", () => api({ baseURL: 'https://chatgpt.com/backend-api/codex' }), false],
    ["a ChatGPT subscription on OpenAI's host", () => subscription('https://api.openai.com/v1'), false],
  ])('%s: the PDF goes as a file or a note, and the round report says which', async (_name, adapter, sent) => {
    const { input, round } = await send(adapter(), [from('User', text('hi')), from('User', text('read'), document())]);
    expect(input[1].content).toEqual([{ type: 'input_text', text: 'read' }, sent ? file() : note()]);
    expect(round).toMatchObject({ fidelity: 'established', altered: { messages: sent ? [] : [1] } });
  });

  it("the config's document limit applies", async () => {
    const { input } = await send(api(), [from('User', document(pdf(1000)), document(pdf(1001)))], { media: { documents: { maxSizeBytes: 1000 } } });
    expect(input[0].content).toEqual([file(pdf(1000)), note()]);
  });

  it('a request is refused, and not sent without the file, when even the note does not fit', async () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '1024');
    const long = text('a'.repeat(900));
    expect((await send(api(), [from('User', long)])).input).toHaveLength(1);
    await expect(send(api(), [from('User', long, document())])).rejects.toThrow('request exceeds the byte cap');
    expect(fetch).not.toHaveBeenCalled();
  });

  it("a caller's native input_file goes as given beside a noted document", async () => {
    const native = { type: 'message', role: 'user', content: [file(pdf(), 'native.pdf')] };
    const { input, round } = await send(subscription(undefined, false), [
      from('User', { ...text(''), rawItem: native }),
      { ...from('User', text('')), metadata: { openaiResponsesItems: [native] } },
      from('User', document()),
    ]);
    expect(input).toEqual([native, native, { type: 'message', role: 'user', content: [note()] }]);
    expect(round?.altered.messages).toEqual([2]);
  });
});
