import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpenRouterAdapter, fromOpenRouterMessage } from '../../src/providers/openrouter.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { Membrane } from '../../src/membrane.js';
import { sseResponse } from '../helpers/sse-fixtures.js';
import type { NormalizedRequest } from '../../src/types/index.js';

// antra-tess/membrane#95: one malformed tool_calls entry failed the whole response.
const usage = { prompt_tokens: 7, completion_tokens: 3 };
const good = { id: 'call_1', type: 'function', function: { name: 'noop', arguments: '{"a":1}' } };
const malformed = [{}, null, 0, 'x', { function: null }, { function: {} }, { function: { name: 5 } }];

function request(): NormalizedRequest {
  return {
    messages: [{ participant: 'User', content: [{ type: 'text', text: 'hello' }] }],
    system: [], promptCaching: false, toolMode: 'native',
    tools: [{ name: 'noop', description: 'noop', inputSchema: { type: 'object' } }],
    config: { model: 'test-model', maxTokens: 128 },
  };
}
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('OpenRouter malformed tool_calls entries', () => {
  it('skips each malformed entry, keeps the well-formed call, and warns once without provider content', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const blocks = fromOpenRouterMessage({ role: 'assistant', content: 'kept', tool_calls: [...malformed, good] } as any);
    expect(blocks).toEqual([
      { type: 'text', text: 'kept' },
      { type: 'tool_use', id: 'call_1', name: 'noop', input: { a: 1 } },
    ]);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0]![0])).toContain('skipped tool_calls entry');
  });

  it('complete: tool_calls [{}] keeps the text and usage instead of failing the response', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      choices: [{ message: { role: 'assistant', content: 'kept', tool_calls: [{}] }, finish_reason: 'stop' }],
      usage,
    }))));
    const membrane = new Membrane(new OpenRouterAdapter({ apiKey: 'test' }), { formatter: new NativeFormatter() });
    const result = await membrane.complete(request());
    expect(result.content).toEqual([{ type: 'text', text: 'kept' }]);
    expect(result.usage).toMatchObject({ inputTokens: 7, outputTokens: 3 });
  });

  it('stream: a null tool_calls entry does not swallow finish_reason and usage of its frame', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse([
      JSON.stringify({ choices: [{ delta: { content: 'kept', tool_calls: [null] }, finish_reason: 'stop' }], usage }),
    ])));
    const chunks: string[] = [];
    const response = await new OpenRouterAdapter({ apiKey: 'test' }).stream(
      { messages: [{ role: 'user', content: 'hello' }], model: 'test-model', maxTokens: 128 } as any,
      { onChunk: (chunk) => chunks.push(chunk) },
    );
    expect(chunks).toEqual(['kept']);
    expect(response.content).toEqual([{ type: 'text', text: 'kept' }]);
    expect(response.stopReason).toBe('end_turn');
    expect(response.usage).toMatchObject({ inputTokens: 7, outputTokens: 3 });
  });

  it('complete: finish_reason tool_calls with every call skipped keeps the provider tool_use stop and counts the skip', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      choices: [{ message: { role: 'assistant', content: 'calling', tool_calls: [{}] }, finish_reason: 'tool_calls' }],
      usage,
    }))));
    const response = await new OpenRouterAdapter({ apiKey: 'test' }).complete(
      { messages: [{ role: 'user', content: 'hello' }], model: 'test-model', maxTokens: 128 } as any,
    );
    expect(response.content).toEqual([{ type: 'text', text: 'calling' }]);
    expect(response.stopReason).toBe('tool_use');
    expect(response.providerStopReason).toBe('tool_calls');
  });

  it('complete: a well-formed call still stops with tool_use', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      choices: [{ message: { role: 'assistant', content: null, tool_calls: [good] }, finish_reason: 'tool_calls' }],
      usage,
    }))));
    const response = await new OpenRouterAdapter({ apiKey: 'test' }).complete(
      { messages: [{ role: 'user', content: 'hello' }], model: 'test-model', maxTokens: 128 } as any,
    );
    expect(response.content).toEqual([{ type: 'tool_use', id: 'call_1', name: 'noop', input: { a: 1 } }]);
    expect(response.stopReason).toBe('tool_use');
  });

  it('an empty function.name is malformed', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const blocks = fromOpenRouterMessage({
      role: 'assistant', content: 'kept', tool_calls: [{ id: 'c1', type: 'function', function: { name: '', arguments: '{}' } }],
    } as any);
    expect(blocks).toEqual([{ type: 'text', text: 'kept' }]);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('stream: a call with an id but no name is skipped and the turn keeps the provider tool_use stop', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse([
      JSON.stringify({
        choices: [{ delta: { content: 'calling', tool_calls: [{ id: 'c1', function: { arguments: '{}' } }] }, finish_reason: 'tool_calls' }],
        usage,
      }),
    ])));
    const response = await new OpenRouterAdapter({ apiKey: 'test' }).stream(
      { messages: [{ role: 'user', content: 'hello' }], model: 'test-model', maxTokens: 128 } as any,
      { onChunk: () => {} },
    );
    expect(response.content).toEqual([{ type: 'text', text: 'calling' }]);
    expect(response.stopReason).toBe('tool_use');
  });

  // R1-1: the drop is a structured record, and the provider's own stop reason stays.
  it('membrane.complete: a skipped call is reported as a tool_calls_skipped anomaly under the tool_use stop', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      id: 'gen-1',
      choices: [{ message: { role: 'assistant', content: 'Let me read it.', tool_calls: [{}] }, finish_reason: 'tool_calls' }],
      usage,
    }))));
    const membrane = new Membrane(new OpenRouterAdapter({ apiKey: 'test' }), { formatter: new NativeFormatter() });
    const result = await membrane.complete(request());
    expect(result.stopReason).toBe('tool_use');
    expect(result.toolCalls).toEqual([]);
    expect(result.details.anomalies).toEqual([
      { kind: 'tool_calls_skipped', round: 0, skippedToolCalls: 1, providerStopReason: 'tool_calls', model: expect.any(String) },
    ]);
  });

  it('membrane.stream: a skipped call is reported, and onToolCalls is not called for it', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse([
      JSON.stringify({
        choices: [{ delta: { content: 'Let me read it.', tool_calls: [{ index: 0, id: 'c1', function: { arguments: '{"path":"a.txt"}' } }] }, finish_reason: 'tool_calls' }],
        usage,
      }),
    ])));
    const onToolCalls = vi.fn().mockResolvedValue([]);
    const membrane = new Membrane(new OpenRouterAdapter({ apiKey: 'test' }), { formatter: new NativeFormatter() });
    const result = await membrane.stream(request(), { onToolCalls });
    expect(onToolCalls).not.toHaveBeenCalled();
    expect(result.details.anomalies).toMatchObject([{ kind: 'tool_calls_skipped', round: 0, skippedToolCalls: 1, providerStopReason: 'tool_calls' }]);
  });

  it('a response with no skipped call has no anomaly', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      choices: [{ message: { role: 'assistant', content: 'hi' }, finish_reason: 'stop' }],
      usage,
    }))));
    const membrane = new Membrane(new OpenRouterAdapter({ apiKey: 'test' }), { formatter: new NativeFormatter() });
    expect((await membrane.complete(request())).details.anomalies).toBeUndefined();
  });

  // R1-2: one warning per response, however the malformed entry arrives.
  it.each([
    ['[{}]', [{}]],
    ['[{ function: {} }]', [{ function: {} }]],
    ['no id, no name, arguments only', [{ index: 0, function: { arguments: '{"a":1}' } }]],
    ['an id and no name', [{ index: 0, id: 'c1' }]],
    ['a good call beside a nameless one', [{ index: 0, id: 'g', function: { name: 'noop', arguments: '{}' } }, { index: 1, id: 'c1' }]],
  ])('stream: tool_calls %s gives one skip warning and a count of 1', async (_label, toolCalls) => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse([
      JSON.stringify({ choices: [{ delta: { content: 'x', tool_calls: toolCalls }, finish_reason: 'tool_calls' }], usage }),
    ])));
    const response = await new OpenRouterAdapter({ apiKey: 'test' }).stream(
      { messages: [{ role: 'user', content: 'hello' }], model: 'test-model', maxTokens: 128 } as any,
      { onChunk: () => {} },
    );
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0]![0])).toContain('skipped tool_calls entry');
    expect(response.skippedToolCalls).toBe(1);
  });

  // R2-1: the count is of lost calls, not of fragments that carry nothing.
  const head = { index: 0, id: 'c1', type: 'function', function: { name: 'noop', arguments: '' } };
  const args = { index: 0, function: { arguments: '{"a":1}' } };
  it.each([
    ['empty arguments between the pieces', [head, { index: 0, function: { arguments: '' } }, args]],
    ['an empty function object between the pieces', [head, { index: 0, type: 'function', function: {} }, args]],
    ['a null entry between the pieces', [head, null, args]],
    ['an empty fragment before the call', [{ index: 0, function: { arguments: '' } }, head, args]],
    ['a null entry before the call', [null, head, args]],
    ['an empty fragment with a slot before a call without one', [{ index: 0, function: { arguments: '' } }, { id: 'c1', type: 'function', function: { name: 'noop', arguments: '{"a":1}' } }]],
  ])('stream: %s is not a skipped call', async (_label, fragments) => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse(fragments.map((tc, i) =>
      JSON.stringify({ choices: [{ delta: { tool_calls: [tc] }, finish_reason: i === fragments.length - 1 ? 'tool_calls' : null }], usage }),
    ))));
    const response = await new OpenRouterAdapter({ apiKey: 'test' }).stream(
      { messages: [{ role: 'user', content: 'hello' }], model: 'test-model', maxTokens: 128 } as any,
      { onChunk: () => {} },
    );
    expect(response.content).toEqual([{ type: 'tool_use', id: 'c1', name: 'noop', input: { a: 1 } }]);
    expect(response.skippedToolCalls ?? 0).toBe(0);
    expect(warn).not.toHaveBeenCalled();
  });

  // R2-3: a streamed name that is not a string drops the call, so it is counted.
  it.each([
    ['a numeric name', [{ index: 0, id: 'c1', function: { name: 5, arguments: '{}' } }], 1],
    ['an unusable index on a named call', [{ index: 'x', id: 'c1', function: { name: 'noop', arguments: '{}' } }], 1],
    ['two pieces of one call under an unusable index', [{ index: 'x', id: 'c1', function: { name: 'noop' } }, { index: 'x', id: 'c1', function: { arguments: '{}' } }], 1],
    ['two empty fragments of one slot that never became a call', [{ index: 0 }, { index: 0 }], 1],
  ])('stream: %s is counted', async (_label, toolCalls, count) => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse([
      JSON.stringify({ choices: [{ delta: { content: 'x', tool_calls: toolCalls }, finish_reason: 'tool_calls' }], usage }),
    ])));
    const response = await new OpenRouterAdapter({ apiKey: 'test' }).stream(
      { messages: [{ role: 'user', content: 'hello' }], model: 'test-model', maxTokens: 128 } as any,
      { onChunk: () => {} },
    );
    expect(response.content).toEqual([{ type: 'text', text: 'x' }]);
    expect(response.skippedToolCalls).toBe(count);
  });

  // R2-2: through Membrane a skip is logged by the adapter and by Membrane.
  it('membrane.complete: one skip logs the adapter line and the membrane line', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      choices: [{ message: { role: 'assistant', content: 'x', tool_calls: [{}] }, finish_reason: 'tool_calls' }],
      usage,
    }))));
    const membrane = new Membrane(new OpenRouterAdapter({ apiKey: 'test' }), { formatter: new NativeFormatter() });
    await membrane.complete(request());
    expect(warn).toHaveBeenCalledTimes(2);
  });

  // R1-3: a named call with no string id gets one.
  it('complete: a named call without an id is minted a call_N id that does not collide', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const blocks = fromOpenRouterMessage({
      role: 'assistant', content: null,
      tool_calls: [
        { type: 'function', function: { name: 'read', arguments: '{}' } },
        { id: 'call_1', type: 'function', function: { name: 'noop', arguments: '{}' } },
        { id: 7, type: 'function', function: { name: 'read', arguments: '{}' } },
      ],
    } as any);
    expect(blocks.map((b: any) => b.id)).toEqual(['call_2', 'call_1', 'call_3']);
    expect(warn).toHaveBeenCalledTimes(1);
  });
});
