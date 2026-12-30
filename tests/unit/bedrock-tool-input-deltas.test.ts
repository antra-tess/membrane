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

/** One scripted response per provider call, and the request bodies sent. A
 *  round may be a body of its own, for a response that arrives in parts. */
function scriptedBedrock(rounds: Array<Uint8Array[] | ReadableStream<Uint8Array>>) {
  const sent: any[] = [];
  let call = 0;
  vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init?: { body?: string }) => {
    sent.push(JSON.parse(String(init?.body ?? '{}')));
    const round = rounds[call++];
    if (!round) throw new Error(`unscripted provider call ${call}`);
    return { ok: true, status: 200, body: Array.isArray(round) ? streamBody(round) : round };
  }));
  const adapter = new BedrockAdapter({ accessKeyId: 'zz-key', secretAccessKey: 'zz-secret', region: 'us-east-1' });
  return { adapter, sent };
}

/** A body that sends `head`, then nothing until `rest` settles, then `tail`. */
function heldBody(head: Uint8Array[], rest: Promise<void>, tail: Uint8Array[]): ReadableStream<Uint8Array> {
  return new ReadableStream({
    start(controller) {
      for (const frame of head) controller.enqueue(frame);
      void rest.then(() => {
        for (const frame of tail) controller.enqueue(frame);
        controller.close();
      });
    },
  });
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

  it("reports none of a server tool's block, whose input this adapter doesn't parse", async () => {
    const serverTool = [
      chunkFrame({ type: 'content_block_start', index: 0, content_block: { type: 'server_tool_use', id: 'srvtoolu_zz_1', name: 'web_search', input: {} } }),
      chunkFrame({ type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{"query": "zz"}' } }),
      chunkFrame({ type: 'content_block_stop', index: 0 }),
    ];
    const { adapter } = scriptedBedrock([[start, ...serverTool, ...tool(1, FRAGMENTS), ...end('tool_use')]]);
    const seen: Array<[number, string]> = [];
    await adapter.stream(
      { model: MODEL, messages: [{ role: 'user', content: 'zz go' }], maxTokens: 64 } as any,
      { onChunk: () => {}, onToolInputDelta: (index: number, fragment: string) => { seen.push([index, fragment]); } } as any,
    );
    expect(seen).toEqual(FRAGMENTS.map((fragment) => [1, fragment]));
  });

  it('reports a fragment while the rest of the response has not arrived', async () => {
    // The body sends the call's first two fragments and then nothing, until
    // the consumer has been handed a fragment: an adapter that kept them back
    // for the end of the response would never get there.
    let release!: () => void;
    const released = new Promise<void>((resolve) => { release = resolve; });
    const call = tool(1, FRAGMENTS);
    const head = [start, ...text(0, 'zz pre'), ...call.slice(0, 3)];
    const tail = [...call.slice(3), ...end('tool_use')];
    const { adapter } = scriptedBedrock([heldBody(head, released, tail)]);
    const seen: string[] = [];
    let beforeTheRest = 0;
    const result = await adapter.stream(
      { model: MODEL, messages: [{ role: 'user', content: 'zz go' }], maxTokens: 64 } as any,
      {
        onChunk: () => {},
        onToolInputDelta: (_index: number, fragment: string) => {
          seen.push(fragment);
          if (seen.length === 2) { beforeTheRest = seen.length; release(); }
        },
      } as any,
    );
    expect(beforeTheRest).toBe(2);
    expect(seen).toEqual(FRAGMENTS);
    expect(result.stopReason).toBe('tool_use');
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

  it('leaves the eager flag out for Sonnet 4.5, which refuses a request that carries it on Bedrock', async () => {
    const tools = [{ name: 'say', description: 'zz', input_schema: { type: 'object' }, eager_input_streaming: true }];
    for (const model of ['claude-sonnet-4-5-20250929', 'us.anthropic.claude-sonnet-4-5-20250929-v1:0']) {
      const { adapter, sent } = scriptedBedrock([[start, ...text(0, 'zz'), ...end('end_turn')]]);
      await adapter.stream({ model, messages: [{ role: 'user', content: 'zz go' }], maxTokens: 64, tools } as any, { onChunk: () => {} } as any);
      expect(sent[0].tools).toEqual([{ name: 'say', description: 'zz', input_schema: { type: 'object' } }]);
    }
  });
});
