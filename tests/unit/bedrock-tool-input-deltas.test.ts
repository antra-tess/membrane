/**
 * The Bedrock adapter reports a tool call's argument fragments
 * (onToolInputDelta), so emitToolInputDeltas streams them there as it does
 * with the Anthropic adapter.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { NativeFormatter } from '../../src/formatters/native.js';
import { Membrane } from '../../src/membrane.js';
import { BedrockAdapter } from '../../src/providers/bedrock.js';
import type { NormalizedRequest, StreamEvent } from '../../src/types/index.js';
import { chunkFrame, streamBody } from '../helpers/bedrock-event-stream.js';

afterEach(() => {
  vi.unstubAllGlobals();
});

const MODEL = 'us.anthropic.claude-zz-1-v1:0';
const FRAGMENTS = ['{"voice": "zz", "te', 'xt": "Hello', ' there.\\nYes"}'];
const SAID = { voice: 'zz', text: 'Hello there.\nYes' };

const start = chunkFrame({ type: 'message_start', message: { usage: { input_tokens: 10 } } });
const text = (index: number, value: string) => [
  chunkFrame({ type: 'content_block_start', index, content_block: { type: 'text', text: '' } }),
  chunkFrame({ type: 'content_block_delta', index, delta: { type: 'text_delta', text: value } }),
  chunkFrame({ type: 'content_block_stop', index }),
];
const tool = (index: number, fragments: string[]) => [
  chunkFrame({ type: 'content_block_start', index, content_block: { type: 'tool_use', id: 'toolu_zz_1', name: 'say', input: {} } }),
  ...fragments.map((partial_json) => chunkFrame({ type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json } })),
  chunkFrame({ type: 'content_block_stop', index }),
];
const end = (stop_reason: string) => [
  chunkFrame({ type: 'message_delta', delta: { stop_reason }, usage: { output_tokens: 5 } }),
  chunkFrame({ type: 'message_stop' }),
];

/** One scripted response per provider call, and the request bodies sent. */
function scriptedBedrock(rounds: Uint8Array[][]) {
  const sent: any[] = [];
  let call = 0;
  vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init?: { body?: string }) => {
    sent.push(JSON.parse(String(init?.body ?? '{}')));
    const frames = rounds[call++];
    if (!frames) throw new Error(`unscripted provider call ${call}`);
    return { ok: true, status: 200, body: streamBody(frames) };
  }));
  const adapter = new BedrockAdapter({ accessKeyId: 'zz-key', secretAccessKey: 'zz-secret', region: 'us-east-1' });
  return { adapter, sent };
}

describe('Bedrock tool input deltas', () => {
  it('reports each non-empty fragment of a tool call to onToolInputDelta, by its block', async () => {
    const { adapter } = scriptedBedrock([[start, ...text(0, 'zz pre'), ...tool(1, ['', ...FRAGMENTS]), ...end('tool_use')]]);
    const seen: Array<[number, string]> = [];
    const result = await adapter.stream(
      { model: MODEL, messages: [{ role: 'user', content: 'zz go' }], maxTokens: 64 } as any,
      { onChunk: () => {}, onToolInputDelta: (index: number, fragment: string) => { seen.push([index, fragment]); } } as any,
    );
    expect(seen).toEqual(FRAGMENTS.map((fragment) => [1, fragment]));
    expect((result.content as Array<{ type: string; input?: unknown }>).find((block) => block.type === 'tool_use')?.input).toEqual(SAID);
  });

  it('streams them as tokens under emitToolInputDeltas, before the call, and sends the eager flag', async () => {
    const { adapter, sent } = scriptedBedrock([
      [start, ...text(0, 'zz pre'), ...tool(1, FRAGMENTS), ...end('tool_use')],
      [start, ...text(0, 'zz done'), ...end('end_turn')],
    ]);
    const request: NormalizedRequest = {
      messages: [{ participant: 'User', content: [{ type: 'text', text: 'zz go' }] }],
      config: { model: MODEL, maxTokens: 64 },
      toolMode: 'native',
      tools: [{
        name: 'say', description: 'zz',
        inputSchema: { type: 'object', properties: { voice: { type: 'string' }, text: { type: 'string' } } },
        eagerInputStreaming: true,
      }],
    };
    const stream = new Membrane(adapter, { formatter: new NativeFormatter() }).streamYielding(request, { emitToolInputDeltas: true });
    const events: StreamEvent[] = [];
    for await (const event of stream as AsyncIterable<StreamEvent>) {
      events.push(event);
      if (event.type === 'tool-calls') stream.provideToolResults(event.calls.map((c) => ({ toolUseId: c.id, content: 'ok', isError: false })));
      else if (event.type === 'complete') break;
      else if (event.type === 'error' || event.type === 'aborted') throw new Error(`stream ended with ${event.type}`);
    }
    const fragments = events.filter((e): e is Extract<StreamEvent, { type: 'tokens' }> => e.type === 'tokens' && e.meta.toolCallPart === 'input');
    expect(fragments.map((e) => e.content)).toEqual(FRAGMENTS);
    expect(fragments.map((e) => e.meta)).toEqual(FRAGMENTS.map(() => ({
      type: 'tool_call', visible: false, blockIndex: 1, toolCallPart: 'input', toolId: 'toolu_zz_1', toolName: 'say',
    })));
    const called = events.findIndex((e) => e.type === 'tool-calls');
    expect(events.indexOf(fragments.at(-1)!)).toBeLessThan(called);
    expect((events[called] as Extract<StreamEvent, { type: 'tool-calls' }>).calls.map((c) => [c.id, c.input])).toEqual([['toolu_zz_1', SAID]]);
    expect(sent[0].tools).toHaveLength(1);
    expect(sent[0].tools[0]).toMatchObject({ name: 'say', eager_input_streaming: true });
  });
});
