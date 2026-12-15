import { afterEach, describe, expect, it, vi } from 'vitest';
import { AnthropicXmlFormatter } from '../../src/formatters/anthropic-xml.js';
import { Membrane } from '../../src/membrane.js';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';
import { GeminiAdapter } from '../../src/providers/gemini.js';
import { SSELineParser } from '../../src/providers/utils.js';
import { IncrementalXmlParser } from '../../src/utils/stream-parser.js';
import type { ProviderAdapter, ProviderRequest } from '../../src/types/index.js';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const REQUEST: ProviderRequest = {
  model: 'claude-zz-1', maxTokens: 64,
  messages: [{ role: 'user', content: [{ type: 'text', text: 'zz' }] }],
};

const pieces = (text: string, size: number): string[] =>
  Array.from({ length: Math.ceil(text.length / size) }, (_, i) => text.slice(i * size, (i + 1) * size));

/** Sends `text` a few bytes at a time, so network chunks end inside characters. */
function stubFetchInBytes(text: string, size: number): void {
  const bytes = new TextEncoder().encode(text);
  let at = 0;
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      if (at >= bytes.length) return controller.close();
      controller.enqueue(bytes.slice(at, at += size));
    },
  });
  vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })));
}

function toolCallBody(fragments: string[]): string {
  return [
    { type: 'message_start', message: { id: 'msg_zz', type: 'message', role: 'assistant', model: REQUEST.model, content: [], usage: { input_tokens: 1, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'toolu_zz', name: 'zz_write', input: {} } },
    ...fragments.map((partial_json) => ({ type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json } })),
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use', stop_sequence: null }, usage: { output_tokens: 1 } },
  ].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
}

const anthropic = () => new AnthropicAdapter({ apiKey: 'test', cacheKeepalive: { enabled: false } });

describe('a long streamed response takes work in proportion to its length', () => {
  it('Anthropic: a tool call\'s arguments are parsed once, not again on every fragment', async () => {
    const input = { rows: Array.from({ length: 2_000 }, (_, i) => `zz ${i}`) };
    const fragments = pieces(JSON.stringify(input), 10);
    stubFetchInBytes(toolCallBody(fragments), 4_096);
    let parsedChars = 0;
    const parse = JSON.parse;
    vi.spyOn(JSON, 'parse').mockImplementation((text, reviver) => {
      parsedChars += String(text).length;
      return parse(text, reviver);
    });

    const response = await anthropic().stream(REQUEST, { onChunk: () => {} });

    expect((response.content as Array<{ input: unknown }>)[0]!.input).toEqual(input);
    expect(parsedChars).toBeLessThan(2 * toolCallBody(fragments).length);
  });

  it('XML: a chunk doesn\'t read the whole text so far', async () => {
    const read = vi.spyOn(IncrementalXmlParser.prototype, 'getAccumulated');
    const response = await xmlReply(Array.from({ length: 2_000 }, () => 'zz '));
    expect(response.rawAssistantText).toHaveLength(6_000);
    expect(read.mock.calls.length).toBeLessThan(50);
  });

  it('SSE: a line that spans many network chunks is split once', () => {
    const parser = new SSELineParser();
    const split = vi.spyOn(String.prototype, 'split');
    const lines = [...pieces(`data: ${'z'.repeat(10_000)}`, 10), '\n'].flatMap((chunk) => parser.feed(chunk));
    const splits = split.mock.calls.length;
    split.mockRestore();
    expect(lines).toEqual(['z'.repeat(10_000)]);
    expect(splits).toBe(1);
  });
});

/** Escapes, a multi-byte character, and one outside the BMP, whose JSON may be a pair of \u escapes. */
const AWKWARD = 'zz "quoted" \\ back\nline\ttab \u0001 café 漢 😀 end';

describe('fragments that end anywhere', () => {
  it.each([1, 2, 3, 5])('Anthropic: arguments cut every %i characters, inside escapes, read back whole', async (size) => {
    const input = { path: 'zz', content: AWKWARD, count: -1.5e3 };
    const json = JSON.stringify(input).replace(/[\u0080-￿]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`);
    const fragments = pieces(json, size);
    stubFetchInBytes(toolCallBody(fragments), 7);
    const deltas: string[] = [];

    const response = await anthropic().stream(REQUEST, { onChunk: () => {}, onToolInputDelta: (_, delta) => { deltas.push(delta); } });

    expect((response.content as Array<{ input: unknown }>)[0]!.input).toEqual(input);
    expect(deltas).toEqual(fragments);
  });

  it.each([1, 2, 3, 7])('Gemini: a line cut every %i bytes, inside characters, reads back whole', async (size) => {
    const frame = { candidates: [{ content: { role: 'model', parts: [{ text: AWKWARD }] }, finishReason: 'STOP' }] };
    stubFetchInBytes(`data: ${JSON.stringify(frame)}\n\n`, size);
    const response = await new GeminiAdapter({ apiKey: 'test' }).stream({ ...REQUEST, model: 'gemini-2.5-pro' }, { onChunk: () => {} });
    expect(response.content).toEqual([{ type: 'text', text: AWKWARD }]);
  });

  it.each([1, 2, 3, 4, 5, 6, 7, 8, 1_000])('XML: a stop is found and cut off with chunks of %i characters', async (size) => {
    const kept = `${AWKWARD} <b>not a tag</b> zz-st zz-sto `;
    // The longer stop starts first and the shorter one ends first, which is where a provider would stop.
    const response = await xmlReply(pieces(`${kept}<<zz-stop>> after zz-stop`, size), ['<<zz-stop>>', 'zz-stop']);
    expect(response.rawAssistantText).toBe(`${kept}<<`);
    expect(response.details.stop).toMatchObject({ reason: 'stop_sequence', triggeredSequence: 'zz-stop' });
  });
});

async function xmlReply(chunks: string[], stopSequences: string[] = []) {
  const adapter = {
    name: 'zz-chunks',
    supportsModel: () => true,
    stream: async (_request, callbacks) => {
      for (const chunk of chunks) callbacks.onChunk(chunk);
      return {
        content: [{ type: 'text', text: chunks.join('') }], stopReason: 'end_turn',
        usage: { inputTokens: 1, outputTokens: 1 }, model: 'zz', rawRequest: null, raw: null,
      };
    },
  } as ProviderAdapter;
  const response = await new Membrane(adapter, { formatter: new AnthropicXmlFormatter({ toolMode: 'xml' }) }).stream({
    messages: [{ participant: 'user', content: [{ type: 'text', text: 'zz' }] }],
    config: { model: 'zz', maxTokens: 64 },
    stopSequences,
  });
  if ('aborted' in response && response.aborted) throw new Error('aborted');
  return response as Exclude<typeof response, { aborted: true }>;
}
