import { afterEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import type { BuildOptions } from '../../src/formatters/types.js';
import { OpenAIResponsesAPIAdapter, type OpenAIResponsesAPIAdapterConfig } from '../../src/providers/openai-responses-api.js';
import type { MembraneConfig, NormalizedMessage, ProviderAdapter, RoundReport } from '../../src/types/index.js';
import { FidelityNotes } from '../../src/utils/fidelity.js';

const pdf = (bytes = 15) => Buffer.from('%PDF-1.4\n%%EOF\n'.padEnd(bytes, ' ')).toString('base64');
const dataUrl = (data: string) => `data:application/pdf;base64,${data}`;
const file = (data = pdf(), filename = 'document.pdf') => ({ type: 'input_file', filename, file_data: dataUrl(data) });
const note = (kb = 0, type = 'application/pdf') => ({ type: 'input_text', text: `[Document: ${type}, ~${kb}KB, not shown to you]` });
const text = (value: string) => ({ type: 'text', text: value });
const document = (data = pdf(), mediaType = 'application/pdf', extra: object = {}) =>
  ({ type: 'document', source: { type: 'base64', data, mediaType }, ...extra });
const from = (participant: string, ...content: unknown[]) => ({ participant, content }) as NormalizedMessage;

function build(messages: NormalizedMessage[], options: Partial<BuildOptions> = { inputFiles: {} }) {
  const fidelity = new FidelityNotes();
  const items = new OpenAIResponsesFormatter()
    .buildMessages(messages, { participantMode: 'multiuser', assistantParticipant: 'Agent', fidelity, ...options }).messages as any[];
  return { items, parts: items.flatMap((item) => item.content ?? []), altered: [...fidelity.altered] };
}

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
  ])('filename %j is sent as %s', (filename, sent) => {
    expect(build([from('User', document(pdf(), 'application/pdf', { filename }))]).parts).toEqual([file(pdf(), sent)]);
  });

  it.each([
    ["in MCP's form", { type: 'document', data: pdf(), mimeType: 'application/pdf' }],
    ['with another label', document(pdf(), 'application/octet-stream')],
    ['with line breaks in its base64', document(`\n${pdf(90).replace(/.{76}/g, '$&\r\n')}\n`), pdf(90)],
  ])('a PDF %s goes the same way', (_name, block, data = pdf()) => {
    expect(build([from('User', block)]).parts).toEqual([file(data)]);
  });

  it.each([
    ['another type', document(Buffer.alloc(3072).toString('base64'), 'application/zip'), note(3, 'application/zip')],
    ['a PDF label on data that is no PDF', document(Buffer.from('plain text').toString('base64')), note()],
    ['a PDF with no data', document(''), note()],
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
    const { parts, altered } = build([from('User', document(pdf(100))), from('User', document(pdf(101)))], { inputFiles: { maxSizeBytes: 100 } });
    expect(parts).toEqual([file(pdf(100)), note()]);
    expect(altered).toEqual([1]);
  });
});

describe('PDFs and the request byte cap', () => {
  const warn = () => vi.spyOn(console, 'warn').mockImplementation(() => {});

  it('a PDF is sent when the input with it is exactly at the cap, and noted one over', () => {
    const messages = [from('User', text('"read"'), document(pdf(3000), 'application/pdf', { filename: 'a "b".pdf' }))];
    const full = JSON.stringify(build(messages).items).length;
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(full));
    expect(build(messages).parts[1].type).toBe('input_file');
    const warned = warn();
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(full - 1));
    expect(build(messages).parts[1]).toEqual(note(3));
    expect(warned).toHaveBeenCalledTimes(1);
  });

  it('the newest PDFs that fit are sent, and one too large for any request costs the others nothing', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '10000');
    warn();
    const { parts, altered } = build([3000, 3001, 3002, 9000].map((bytes) => from('User', document(pdf(bytes)))));
    expect(parts).toEqual([note(3), file(pdf(3001)), file(pdf(3002)), note(9)]);
    expect(altered.sort()).toEqual([0, 3]);
  });

  it('a history whose PDFs together pass the cap many times is never serialized whole', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '20000');
    warn();
    const messages = Array.from({ length: 40 }, () => from('User', document(pdf(9000))));
    const stringify = vi.spyOn(JSON, 'stringify');
    const { parts } = build(messages);
    const longest = Math.max(...stringify.mock.results.map(({ value }) => String(value).length));
    stringify.mockRestore();
    expect(parts.filter((part) => part.type === 'input_file')).toHaveLength(1);
    expect(longest).toBeLessThanOrEqual(20000);
  });
});

describe('a document in a user message, sent by Membrane', () => {
  const api = (config: OpenAIResponsesAPIAdapterConfig = {}) => new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test', ...config });
  const subscription = () => new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: async () => ({ token: 'test' }) });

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
    ["OpenAI's regional API", () => api({ baseURL: 'https://eu.api.openai.com/v1' }), true],
    ["OpenAI's API, turned off", () => api({ acceptsInputFiles: false }), false],
    ['another endpoint', () => api({ baseURL: 'http://localhost:11434/v1' }), false],
    ["a host that only starts like OpenAI's", () => api({ baseURL: 'https://api.openai.com.example.net/v1' }), false],
    ['another endpoint, turned on', () => api({ baseURL: 'http://localhost:11434/v1', acceptsInputFiles: true }), true],
    ['a ChatGPT subscription', subscription, false],
  ])('%s: the PDF goes as a file or a note, and the round report says which', async (_name, adapter, sent) => {
    const { input, round } = await send(adapter(), [from('User', text('hi')), from('User', text('read'), document())]);
    expect(input[1].content).toEqual([{ type: 'input_text', text: 'read' }, sent ? file() : note()]);
    expect(round).toMatchObject({ fidelity: 'established', altered: { messages: sent ? [] : [1] } });
  });

  it("the config's document limit applies", async () => {
    const { input } = await send(api(), [from('User', document(pdf(100)), document(pdf(101)))], { media: { documents: { maxSizeBytes: 100 } } });
    expect(input[0].content).toEqual([file(pdf(100)), note()]);
  });

  it("a caller's native input_file goes as given beside a noted document", async () => {
    const native = { type: 'message', role: 'user', content: [file(pdf(), 'native.pdf')] };
    const { input, round } = await send(subscription(), [
      from('User', { ...text(''), rawItem: native }),
      { ...from('User', text('')), metadata: { openaiResponsesItems: [native] } },
      from('User', document()),
    ]);
    expect(input).toEqual([native, native, { type: 'message', role: 'user', content: [note()] }]);
    expect(round?.altered.messages).toEqual([2]);
  });
});
