import { afterEach, expect, it, vi } from 'vitest';
import { AnthropicXmlFormatter } from '../../src/formatters/anthropic-xml.js';
import { Membrane } from '../../src/membrane.js';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';
import { SSELineParser } from '../../src/providers/utils.js';
import type { NormalizedResponse, ProviderAdapter } from '../../src/types/index.js';
import { IncrementalXmlParser } from '../../src/utils/stream-parser.js';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** Escapes, multi-byte characters and a surrogate pair, for fragments to end inside. */
const AWKWARD = 'zz "quoted" \\ back\nline \u0001 café 漢 😀 end ';

const cut = <T extends string | Uint8Array>(whole: T, size: number): T[] =>
  Array.from({ length: Math.ceil(whole.length / size) }, (_, i) => whole.slice(i * size, (i + 1) * size) as T);

it('Anthropic: a tool call\'s arguments are parsed once, wherever their fragments end', async () => {
  // Objects, since the SDK's partial parser drops a list's trailing strings before it parses.
  const input = { rows: Array.from({ length: 200 }, (_, i) => ({ text: AWKWARD + i })) };
  const fragments = cut(JSON.stringify(input).replaceAll('漢', '\\u6f22'), 7);
  const sse = [
    { type: 'message_start', message: { id: 'msg_zz', type: 'message', role: 'assistant', model: 'claude-zz-1', content: [], usage: { input_tokens: 1, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'toolu_zz', name: 'zz_write', input: {} } },
    ...fragments.map((partial_json) => ({ type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json } })),
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use', stop_sequence: null }, usage: { output_tokens: 1 } },
  ].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  const network = cut(new TextEncoder().encode(sse), 101).values();
  vi.stubGlobal('fetch', async () => new Response(new ReadableStream({
    pull(controller) {
      const { value, done } = network.next();
      if (done) controller.close();
      else controller.enqueue(value);
    },
  }), { headers: { 'content-type': 'text/event-stream' } }));
  const parse = vi.spyOn(JSON, 'parse');

  const response = await new AnthropicAdapter({ apiKey: 'zz', cacheKeepalive: { enabled: false } }).stream(
    { model: 'claude-zz-1', maxTokens: 64, messages: [{ role: 'user', content: 'zz' }] }, { onChunk: () => {} },
  );

  expect(response.content).toMatchObject([{ type: 'tool_use', input }]);
  const parsedChars = parse.mock.calls.reduce((sum, [text]) => sum + text.length, 0);
  expect(parsedChars).toBeLessThan(2 * sse.length);
});

it('XML mode: a chunk doesn\'t read the whole reply so far, and a stop is found wherever chunks end', async () => {
  // The longer stop starts first and the shorter one ends first, which is where a provider stops.
  const kept = `${AWKWARD.repeat(100)}zz-st zz-sto <<`;
  const reply = `${kept}zz-stop>> after zz-stop`;
  const read = vi.spyOn(IncrementalXmlParser.prototype, 'getAccumulated');
  const reads: number[] = [];
  for (const size of [1, 2, 3, 5, 7, 8, 11, reply.length]) {
    read.mockClear();
    const response = await xmlReply(cut(reply, size), ['<<zz-stop>>', 'zz-stop']);
    expect(response.rawAssistantText).toBe(kept);
    expect(response.details.stop.triggeredSequence).toBe('zz-stop');
    reads.push(read.mock.calls.length);
  }
  expect(new Set(reads).size).toBe(1);
});

it('SSE: a line that spans many network chunks is split once', () => {
  const parser = new SSELineParser();
  const split = vi.spyOn(String.prototype, 'split');
  const lines = cut(`data: ${'z'.repeat(10_000)}\n`, 10).flatMap((chunk) => parser.feed(chunk));
  const splits = split.mock.calls.length;
  split.mockRestore();
  expect(lines).toEqual(['z'.repeat(10_000)]);
  expect(splits).toBe(1);
});

function xmlReply(chunks: string[], stopSequences: string[]): Promise<NormalizedResponse> {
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
  return new Membrane(adapter, { formatter: new AnthropicXmlFormatter({ toolMode: 'xml' }) }).stream({
    messages: [{ participant: 'user', content: [{ type: 'text', text: 'zz' }] }],
    config: { model: 'zz', maxTokens: 64 },
    stopSequences,
  }) as Promise<NormalizedResponse>;
}
