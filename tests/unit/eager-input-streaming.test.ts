/** ToolDefinition.eagerInputStreaming reaches the wire as Anthropic's per-tool `eager_input_streaming`. */
import { describe, expect, it } from 'vitest';
import { AnthropicXmlFormatter } from '../../src/formatters/anthropic-xml.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { Membrane } from '../../src/membrane.js';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';
import { MockAdapter } from '../../src/providers/mock.js';
import type { NormalizedMessage, StreamEvent, ToolDefinition } from '../../src/types/index.js';

const MESSAGES: NormalizedMessage[] = [{ participant: 'User', content: [{ type: 'text', text: 'hello' }] }];
const schema = { type: 'object' as const, properties: { text: { type: 'string' } } };
const TOOLS: ToolDefinition[] = [
  { name: 'say', description: 'Speak', inputSchema: schema, eagerInputStreaming: true },
  { name: 'look', description: 'Look', inputSchema: schema },
  { name: 'wave', description: 'Wave', inputSchema: schema, eagerInputStreaming: false },
];

describe('eagerInputStreaming', () => {
  it('the native formatter marks only the tools that ask for it', () => {
    const { nativeTools } = new NativeFormatter().buildMessages(MESSAGES, {
      participantMode: 'multiuser',
      assistantParticipant: 'Claude',
      tools: TOOLS,
    });
    expect(nativeTools).toEqual([
      { name: 'say', description: 'Speak', input_schema: schema, eager_input_streaming: true },
      { name: 'look', description: 'Look', input_schema: schema },
      { name: 'wave', description: 'Wave', input_schema: schema },
    ]);
  });

  it("the XML formatter's native tool mode marks them too", () => {
    const { nativeTools } = new AnthropicXmlFormatter({ toolMode: 'native' }).buildMessages(MESSAGES, {
      participantMode: 'multiuser',
      assistantParticipant: 'Claude',
      tools: TOOLS,
    });
    expect(nativeTools).toEqual([
      { name: 'say', description: 'Speak', input_schema: schema, eager_input_streaming: true },
      { name: 'look', description: 'Look', input_schema: schema },
      { name: 'wave', description: 'Wave', input_schema: schema },
    ]);
  });

  it("the Anthropic adapter's request to the SDK carries the field, after its own tool conversion", async () => {
    // The adapter rewrites tools on the way out (root-union flattening), so
    // what the SDK is handed is what counts, not what the adapter was given.
    const adapter = new AnthropicAdapter({ apiKey: 'zz-key', cacheKeepalive: { enabled: false } });
    const sent: Array<{ tools?: Array<Record<string, unknown>> }> = [];
    const events = [
      { type: 'message_start', message: { id: 'msg_zz', type: 'message', role: 'assistant', model: 'claude-zz-1', content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 10, output_tokens: 1 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
      { type: 'content_block_stop', index: 0 },
      { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 2 } },
    ];
    (adapter as unknown as { client: unknown }).client = {
      withOptions() { return this; },
      messages: {
        stream: async (params: { tools?: Array<Record<string, unknown>> }) => {
          sent.push(params);
          return { controller: { abort() { } }, async *[Symbol.asyncIterator]() { yield* events; } };
        },
      },
    };
    const union: ToolDefinition = {
      name: 'either', description: 'One of two shapes',
      inputSchema: { type: 'object', oneOf: [{ type: 'object', properties: { a: { type: 'string' } } }, { type: 'object', properties: { b: { type: 'string' } } }] },
      eagerInputStreaming: true,
    };
    const stream = new Membrane(adapter, { formatter: new NativeFormatter() }).streamYielding(
      { messages: MESSAGES, tools: [...TOOLS, union], toolMode: 'native', config: { model: 'claude-zz-1', maxTokens: 16 } }, {},
    );
    for await (const event of stream as AsyncIterable<StreamEvent>) {
      if (event.type === 'complete') break;
      if (event.type === 'error' || event.type === 'aborted') throw new Error(`stream ended with ${event.type}`);
    }
    expect(sent).toHaveLength(1);
    expect(sent[0]!.tools!.map((tool) => [tool.name, tool.eager_input_streaming])).toEqual([
      ['say', true], ['look', undefined], ['wave', undefined], ['either', true],
    ]);
    expect((sent[0]!.tools![3]!.input_schema as { oneOf?: unknown }).oneOf, 'the union tool went through the conversion').toBeUndefined();
  });

  it('the provider request carries the field', async () => {
    const adapter = new MockAdapter({ completeDelayMs: 0, streamChunkDelayMs: 0 });
    adapter.queueResponse('ok');
    let raw: { tools?: unknown } | null = null;
    await new Membrane(adapter, { formatter: new NativeFormatter() }).complete(
      { messages: MESSAGES, tools: TOOLS, config: { model: 'mock', maxTokens: 16 } },
      { onRequest: (req) => { raw = req as { tools?: unknown }; } },
    );
    expect(raw!.tools).toEqual([
      { name: 'say', description: 'Speak', input_schema: schema, eager_input_streaming: true },
      { name: 'look', description: 'Look', input_schema: schema },
      { name: 'wave', description: 'Wave', input_schema: schema },
    ]);
  });
});
