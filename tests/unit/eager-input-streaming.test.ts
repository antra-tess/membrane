/** ToolDefinition.eagerInputStreaming reaches the wire as Anthropic's per-tool `eager_input_streaming`. */
import { describe, expect, it } from 'vitest';
import { AnthropicXmlFormatter } from '../../src/formatters/anthropic-xml.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { Membrane } from '../../src/membrane.js';
import { MockAdapter } from '../../src/providers/mock.js';
import type { NormalizedMessage, ToolDefinition } from '../../src/types/index.js';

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
