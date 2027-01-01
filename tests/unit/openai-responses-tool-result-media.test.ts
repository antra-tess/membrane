import { afterEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import type { PrefillFormatter } from '../../src/formatters/types.js';
import { OpenAIResponsesAPIAdapter, type OpenAIResponsesAPIAdapterConfig } from '../../src/providers/openai-responses-api.js';
import { normalizeResponsesInput, responsesToolOutput } from '../../src/providers/responses-input.js';
import type { MembraneConfig, NormalizedMessage, RoundReport } from '../../src/types/index.js';
import { FidelityNotes } from '../../src/utils/fidelity.js';

const base64 = (value: string) => Buffer.from(value).toString('base64');
const PDF = base64('%PDF-1.4 a tool made this');
const MP3 = base64('ID3 a tool said this');
const PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==';

const text = (value: string) => ({ type: 'text', text: value });
const media = (type: string, data: string, mediaType: string, extra: object = {}) =>
  ({ type, source: { type: 'base64', data, mediaType }, ...extra });
const pdf = (data = PDF, extra: object = {}) => media('document', data, 'application/pdf', extra);
const mp3 = () => media('audio', MP3, 'audio/mpeg');

const sentText = (value: string) => ({ type: 'input_text', text: value });
const sentFile = (data = PDF, filename = 'document.pdf') =>
  ({ type: 'input_file', filename, file_data: `data:application/pdf;base64,${data}` });
const sentImage = { type: 'input_image', image_url: `data:image/png;base64,${PNG}` };
const PDF_NOTE = '[Document: application/pdf, ~0KB, not shown to you]';
const MP3_NOTE = '[Audio: audio/mpeg, ~0KB, not shown to you]';
/** The string form of a result whose blocks are these texts and notes. */
const sentString = (...values: string[]) => JSON.stringify(values.map(text));

const api = (config: OpenAIResponsesAPIAdapterConfig = {}) => new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test', ...config });
const subscription = (config: OpenAIResponsesAPIAdapterConfig = {}) =>
  new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: async () => ({ token: 'test' }), ...config });

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

/** Send one tool call per result through Membrane; `altered` holds the indexes of the results reported altered. */
async function send(
  adapter: OpenAIResponsesAPIAdapter,
  formatter: PrefillFormatter,
  results: unknown[],
  config: MembraneConfig = {},
) {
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
  const messages = results.flatMap((content, i) => [
    { participant: 'Agent', content: [{ type: 'tool_use', id: `call_${i}`, name: 'fetch', input: {} }] },
    { participant: 'User', content: [{ type: 'tool_result', toolUseId: `call_${i}`, content }] },
  ]) as NormalizedMessage[];
  const membrane = new Membrane(adapter, { formatter, assistantParticipant: 'Agent', ...config });
  let round: RoundReport | undefined;
  const request = {
    messages: [{ participant: 'User', content: [text('go')] } as NormalizedMessage, ...messages],
    config: { model: 'gpt-5.4', maxTokens: 64 },
  };
  for await (const event of membrane.streamYielding(request)) {
    if (event.type === 'usage' && event.round) round = event.round;
    if (event.type === 'error') throw event.error;
  }
  const outputs: Array<string | unknown[]> = body.input.filter((item: any) => item.type === 'function_call_output').map((item: any) => item.output);
  expect(round?.fidelity).toBe('established');
  return { body: JSON.stringify(body), outputs, altered: [...round!.altered.messages].sort().map((index) => index / 2 - 1) };
}

describe.each([
  ['OpenAIResponsesFormatter, API mode', () => new OpenAIResponsesFormatter(), api, true],
  ['OpenAIResponsesFormatter, another endpoint', () => new OpenAIResponsesFormatter(), () => api({ baseURL: 'http://localhost:1/v1' }), false],
  ['OpenAIResponsesFormatter, subscription', () => new OpenAIResponsesFormatter(), subscription, true],
  ['OpenAIResponsesFormatter, subscription on another endpoint', () => new OpenAIResponsesFormatter(), () => subscription({ baseURL: 'http://localhost:1/codex' }), false],
  ['OpenAIResponsesFormatter, subscription on another endpoint told it takes files', () => new OpenAIResponsesFormatter(), () => subscription({ baseURL: 'http://localhost:1/codex', acceptsInputFiles: true }), true],
  // The adapter converts this formatter's results itself, with notes only.
  ['NativeFormatter, subscription', () => new NativeFormatter(), subscription, false],
] as const)('media in a tool result: %s', (_name, formatter, adapter, takesFiles) => {
  it(`a PDF goes as a ${takesFiles ? 'file' : 'note'}, audio as a note, with an image beside them or not`, async () => {
    const { outputs, altered } = await send(adapter(), formatter(), [
      [text('here'), media('image', PNG, 'image/png'), pdf(PDF, { filename: 'plan' }), mp3()],
      [text('here'), pdf()],
      [mp3()],
      [media('document', base64('PK'), 'application/zip', { filename: 'a "b".zip' })],
    ]);
    expect(outputs).toEqual([
      [sentText('here'), sentImage, takesFiles ? sentFile(PDF, 'plan.pdf') : sentText(PDF_NOTE.replace(':', ' plan:')), sentText(MP3_NOTE)],
      takesFiles ? [sentText('here'), sentFile()] : sentString('here', PDF_NOTE),
      sentString(MP3_NOTE),
      sentString('[Document a "b".zip: application/zip, ~0KB, not shown to you]'),
    ]);
    expect(altered).toEqual(takesFiles ? [0, 2, 3] : [0, 1, 2, 3]);
  });

  it("MCP's form goes the same way", async () => {
    const { outputs } = await send(adapter(), formatter(), [[
      { type: 'document', data: PDF, mimeType: 'application/pdf' }, { type: 'audio', data: MP3, mimeType: 'audio/mpeg' },
    ]]);
    expect(outputs).toEqual([takesFiles ? [sentFile(), sentText(MP3_NOTE)] : sentString(PDF_NOTE, MP3_NOTE)]);
  });

  it('text goes byte for byte as it did', async () => {
    const blocks = [text('one'), text('"two"')];
    const { outputs, altered } = await send(adapter(), formatter(), ['plain', blocks]);
    expect(outputs).toEqual(['plain', '[{"type":"text","text":"one"},{"type":"text","text":"\\"two\\""}]']);
    expect(altered).toEqual([]);
  });
});

it('a server that takes only a string output gets one, the same on every replay, with no base64 in the request', async () => {
  const other = () => api({ baseURL: 'http://localhost:1/v1' });
  const history = [[text('here'), pdf(), mp3()]];
  const first = await send(other(), new OpenAIResponsesFormatter(), history);
  const replay = await send(other(), new OpenAIResponsesFormatter(), [...history, [mp3()], 'done']);
  expect(first.outputs).toEqual([sentString('here', PDF_NOTE, MP3_NOTE)]);
  expect(replay.outputs).toEqual([...first.outputs, sentString(MP3_NOTE), 'done']);
  expect(replay.altered).toEqual([0, 1]);
  for (const { body } of [first, replay]) {
    expect(body).not.toContain(PDF);
    expect(body).not.toContain(MP3);
  }
});

describe('the limits on PDFs', () => {
  const big = (bytes: number) => base64('%PDF-1.4 '.padEnd(bytes, ' '));
  const bigNote = sentText('[Document: application/pdf, ~3KB, not shown to you]');

  it("the config's document limit applies in a tool result", async () => {
    const { outputs, altered } = await send(api(), new OpenAIResponsesFormatter(), [[pdf(big(3000))], [pdf(big(3001))]],
      { media: { documents: { maxSizeBytes: 3000 } } });
    expect(outputs).toEqual([[sentFile(big(3000))], [bigNote]]);
    expect(altered).toEqual([1]);
  });

  it('the newest PDFs that fit the request byte cap go, and the older one is noted and reported', async () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '10000');
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { outputs, altered } = await send(api(), new OpenAIResponsesFormatter(), [3000, 3001, 3002].map((bytes) => [pdf(big(bytes))]));
    expect(outputs).toEqual([[bigNote], [sentFile(big(3001))], [sentFile(big(3002))]]);
    expect(altered).toEqual([0]);
  });

  it('a document that is no PDF is noted and reported where files are taken', async () => {
    const zip = media('document', base64('PK'), 'application/zip');
    const note = '[Document: application/zip, ~0KB, not shown to you]';
    const { outputs, altered } = await send(api(), new OpenAIResponsesFormatter(), [[pdf()], [zip], [pdf(), zip]]);
    expect(outputs).toEqual([[sentFile()], sentString(note), [sentFile(), sentText(note)]]);
    expect(altered).toEqual([1, 2]);
  });

  it('what a file part has no place for is reported: an Anthropic title or context, or a raw item beside the PDF', async () => {
    const { outputs, altered } = await send(api(), new OpenAIResponsesFormatter(), [
      [pdf()], [pdf(PDF, { title: 'Q3' })], [pdf(PDF, { context: 'in USD' })],
      [{ ...text(''), rawItem: { type: 'reasoning', id: 'r' } }, pdf()], [text(''), pdf()],
    ]);
    expect(outputs.map((output) => output.at(-1))).toEqual(Array(5).fill(sentFile()));
    expect(altered).toEqual([1, 2, 3]);
  });
});

it("OpenAI's file limit counts the PDFs of messages and tool results together, and none comes back as the history grows", () => {
  vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '1000000000');
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  const big = (megabytes: number) => pdf(base64('%PDF-1.4 '.padEnd(megabytes * 1_000_000, ' ')), { filename: `${megabytes}.pdf` });
  const user = (...content: unknown[]) => ({ participant: 'User', content });
  const result = (id: string, ...content: unknown[]) => [
    { participant: 'Agent', content: [{ type: 'tool_use', id, name: 'fetch', input: {} }] }, user({ type: 'tool_result', toolUseId: id, content }),
  ];
  const sent = (messages: unknown[]) => (new OpenAIResponsesFormatter().buildMessages(messages as NormalizedMessage[],
    { participantMode: 'multiuser', assistantParticipant: 'Agent', inputFiles: {} }).messages as any[])
    .flatMap((item) => item.content ?? item.output ?? [])
    .map((part) => part.filename ?? part.text.replace(/^\[Document (.*?):.*/, 'note $1'));
  const history = [...result('a', big(15)), user(big(30)), ...result('c', big(10))];
  expect(sent(history)).toEqual(['note 15.pdf', '30.pdf', '10.pdf']);
  expect(sent([...history, user(big(25))])).toEqual(['note 15.pdf', 'note 30.pdf', '10.pdf', '25.pdf']);
});

describe('media in a tool result whose call isn\'t in the input', () => {
  const big = (bytes: number) => base64('%PDF-1.4 '.padEnd(bytes, ' '));
  const call = (id: string) => ({ participant: 'Agent', content: [{ type: 'tool_use', id, name: 'fetch', input: {} }] });
  const result = (id: string, content: unknown, cacheBreakpoint = false) =>
    ({ participant: 'User', content: [{ type: 'tool_result', toolUseId: id, content }], cacheBreakpoint });
  const called = (id: string) => ({ type: 'function_call', call_id: id, name: 'fetch', arguments: '{}' });
  const output = (id: string, value: unknown) => ({ type: 'function_call_output', call_id: id, output: value });
  function build(messages: unknown[], more: object = {}) {
    const fidelity = new FidelityNotes();
    const items = new OpenAIResponsesFormatter().buildMessages(messages as NormalizedMessage[],
      { participantMode: 'multiuser', assistantParticipant: 'Agent', inputFiles: {}, fidelity, ...more }).messages as any[];
    return { items, altered: [...fidelity.altered].sort() };
  }

  it.each([
    ['the request byte cap', 8000, 3000],
    ["OpenAI's 50 MB of files", 1_000_000_000, 30_000_000],
  ])('its PDF is not sent, takes none of %s, and brings no warning', (_name, cap, bytes) => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', String(cap));
    const warned = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const data = big(bytes);
    const { items, altered } = build([call('c'), result('c', [pdf(data)]), result('gone', [pdf(data)])]);
    expect(items.map((item) => item.type)).toEqual(['function_call', 'function_call_output']);
    expect(items[1].output[0].type).toBe('input_file');
    expect(altered).toEqual([2]);
    expect(warned).not.toHaveBeenCalled();
  });

  it('files and cache marks stay on their own results when one before them is left out', () => {
    const { items, altered } = build([
      call('a'), call('b'), result('a', [pdf()], true), result('gone', [pdf()], true), result('b', [pdf(PDF, { filename: 'b' }), mp3()], true),
    ]);
    const marked = { cache_control: { type: 'ephemeral' } };
    expect(items).toEqual([
      called('a'), { ...called('b'), ...marked },
      { ...output('a', [sentFile()]), ...marked },
      { ...output('b', [sentFile(PDF, 'b.pdf'), sentText(MP3_NOTE)]), ...marked },
    ]);
    expect(altered).toEqual([3, 4]);
  });

  it('goes as a file and a note where the request continues an earlier response, which may hold the call', () => {
    const { items, altered } = build([result('earlier', [pdf(), mp3()])], { continuesEarlierResponse: true });
    expect(items).toEqual([output('earlier', [sentFile(), sentText(MP3_NOTE)])]);
    expect(altered).toEqual([0]);
  });

  it("the subscription adapter's own conversion reports a noted result and a left-out one once each", () => {
    const [noted, leftOut] = ['c', 'gone'].map((id) => ({ type: 'tool_result', tool_use_id: id, content: [pdf()] }));
    const heard: unknown[] = [];
    const items = normalizeResponsesInput([called('c'), { role: 'user', content: [leftOut, noted] }] as any, (block) => heard.push(block));
    expect(items).toEqual([called('c'), output('c', sentString(PDF_NOTE))]);
    expect(heard).toHaveLength(2);
    expect(heard[0]).toBe(leftOut);
    expect(heard[1]).toBe(noted);
  });
});

describe('responsesToolOutput', () => {
  it.each([
    ['document', pdf(), 'Document: application/pdf'],
    ['audio', mp3(), 'Audio: audio/mpeg'],
    ['video', media('video', base64('mp4'), 'video/mp4'), 'Video: video/mp4'],
    ['generated image', { type: 'generated_image', data: PNG, mimeType: 'image/png' }, 'Image: image/png'],
  ])('%s: a note, which counts as a loss', (_name, block, said) => {
    expect(responsesToolOutput([block])).toEqual({ output: sentString(`[${said}, ~0KB, not shown to you]`), loses: true });
  });

  it.each([
    ['a text document', { type: 'document', source: { type: 'text', data: 'readable', media_type: 'text/plain' } }],
    ['a linked document', { type: 'document', source: { type: 'url', url: 'https://example.com/a.pdf' } }],
    ['another kind of block', { type: 'resource_link', uri: 'file:///a' }],
  ])('%s holds no inline media, so it keeps the string form', (_name, block) => {
    const content = [text('t'), block];
    expect(responsesToolOutput(content)).toEqual({ output: JSON.stringify(content), loses: true });
  });
});
