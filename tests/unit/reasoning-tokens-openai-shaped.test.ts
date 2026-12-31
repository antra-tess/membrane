/**
 * OpenAI's usage reports reasoning tokens inside the completion count:
 * `completion_tokens_details.reasoning_tokens` on Chat Completions (and the
 * OpenAI-shaped servers OpenRouter and openai-compatible front),
 * `output_tokens_details.reasoning_tokens` on the Responses API. `thinkingTokens`
 * is the field for a count already inside `outputTokens`, and until now only the
 * Gemini adapter set it (#277).
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpenAIAdapter } from '../../src/providers/openai.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import { OpenAICompatibleAdapter } from '../../src/providers/openai-compatible.js';
import { OpenRouterAdapter } from '../../src/providers/openrouter.js';
import { stubFetchWithSseLines } from '../helpers/sse-fixtures.js';
import { Membrane } from '../../src/membrane.js';

afterEach(() => { vi.unstubAllGlobals(); });

const chatUsage = { prompt_tokens: 100, completion_tokens: 60, total_tokens: 160, completion_tokens_details: { reasoning_tokens: 40 } };
function stubChat(usage: unknown, model = 'gpt-5.6-sol') {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
    id: 'chatcmpl_r', object: 'chat.completion', model,
    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    usage,
  }), { status: 200, headers: { 'Content-Type': 'application/json' } })));
}
const chatRequest = { model: 'gpt-5.6-sol', maxTokens: 10, messages: [{ role: 'user', content: 'hi' }] } as any;

describe('reasoning tokens reach thinkingTokens, inside outputTokens as the API counts them', () => {
  it('OpenAIAdapter, whole response and stream', async () => {
    stubChat(chatUsage);
    const whole = await new OpenAIAdapter({ apiKey: 'sk-test' }).complete(chatRequest);
    expect(whole.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]}',
      '{"choices":[{"delta":{},"finish_reason":"stop"}]}',
      JSON.stringify({ choices: [], usage: chatUsage }),
      '[DONE]',
    ]);
    const streamed = await new OpenAIAdapter({ apiKey: 'sk-test' }).stream(chatRequest, { onChunk: () => {} } as any);
    expect(streamed.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
  });

  it('OpenAICompatibleAdapter, whole response and stream', async () => {
    stubChat(chatUsage, 'zz-model');
    const adapter = () => new OpenAICompatibleAdapter({ baseURL: 'http://localhost:9/v1', apiKey: 'zz-key' });
    const whole = await adapter().complete({ ...chatRequest, model: 'zz-model' });
    expect(whole.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      JSON.stringify({ choices: [], usage: chatUsage }),
      '[DONE]',
    ]);
    const streamed = await adapter().stream({ ...chatRequest, model: 'zz-model' }, { onChunk: () => {} } as any);
    expect(streamed.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
  });

  it('OpenRouterAdapter, whole response and stream, beside the cache fields it already reads', async () => {
    const usage = { ...chatUsage, prompt_tokens_details: { cached_tokens: 30 } };
    const request = { ...chatRequest, model: 'openai/gpt-5.6-sol' };
    stubChat(usage, 'openai/gpt-5.6-sol');
    const whole = await new OpenRouterAdapter({ apiKey: 'or-test' }).complete(request);
    expect(whole.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40, cacheReadTokens: 30, cacheConvention: 'cache-inclusive' });
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]}',
      '{"choices":[{"delta":{},"finish_reason":"stop"}]}',
      JSON.stringify({ choices: [], usage }),
      '[DONE]',
    ]);
    const streamed = await new OpenRouterAdapter({ apiKey: 'or-test' }).stream(request, { onChunk: () => {} } as any);
    expect(streamed.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40, cacheReadTokens: 30, cacheConvention: 'cache-inclusive' });
  });

  it('OpenAIResponsesAPIAdapter, whole response and stream', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      id: 'resp_r', model: 'gpt-5.6-sol', status: 'completed',
      output: [{ type: 'message', id: 'msg_r', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }],
      usage: { input_tokens: 100, output_tokens: 60, total_tokens: 160, output_tokens_details: { reasoning_tokens: 40 } },
    }), { status: 200, headers: { 'Content-Type': 'application/json' } })));
    const whole = await new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' }).complete({ model: 'gpt-5.6-sol', messages: [], maxTokens: 10 });
    expect(whole.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    stubFetchWithSseLines([
      '{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_r","role":"assistant","status":"completed","content":[{"type":"output_text","text":"ok"}]}}',
      '{"type":"response.completed","response":{"id":"resp_r","model":"gpt-5.6-sol","status":"completed","output":[],"usage":{"input_tokens":100,"output_tokens":60,"total_tokens":160,"output_tokens_details":{"reasoning_tokens":40}}}}',
    ]);
    const streamed = await new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' }).stream({ model: 'gpt-5.6-sol', messages: [], maxTokens: 10 }, { onChunk: () => {} } as any);
    expect(streamed.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
  });

  it('OpenRouterAdapter stream: a reported zero is zero, an absent count stays absent', async () => {
    const request = { ...chatRequest, model: 'openai/gpt-5.6-sol' };
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      JSON.stringify({ choices: [], usage: { prompt_tokens: 100, completion_tokens: 60, total_tokens: 160, completion_tokens_details: { reasoning_tokens: 0 } } }),
      '[DONE]',
    ]);
    const zero = await new OpenRouterAdapter({ apiKey: 'or-test' }).stream(request, { onChunk: () => {} } as any);
    expect(zero.usage.thinkingTokens).toBe(0);
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      JSON.stringify({ choices: [], usage: { prompt_tokens: 100, completion_tokens: 60, total_tokens: 160 } }),
      '[DONE]',
    ]);
    const none = await new OpenRouterAdapter({ apiKey: 'or-test' }).stream(request, { onChunk: () => {} } as any);
    expect('thinkingTokens' in none.usage).toBe(false);
  });

  it('OpenAICompatibleAdapter: completion_tokens_details null is no count', async () => {
    stubChat({ prompt_tokens: 100, completion_tokens: 60, total_tokens: 160, completion_tokens_details: null }, 'zz-model');
    const whole = await new OpenAICompatibleAdapter({ baseURL: 'http://localhost:9/v1', apiKey: 'zz-key' }).complete({ ...chatRequest, model: 'zz-model' });
    expect('thinkingTokens' in whole.usage).toBe(false);
  });

  it('stays absent when the API reports no reasoning count, and a reported zero is zero', async () => {
    stubChat({ prompt_tokens: 100, completion_tokens: 60, total_tokens: 160 });
    const none = await new OpenAIAdapter({ apiKey: 'sk-test' }).complete(chatRequest);
    expect('thinkingTokens' in none.usage).toBe(false);
    stubChat({ prompt_tokens: 100, completion_tokens: 60, total_tokens: 160, completion_tokens_details: { reasoning_tokens: 0 } });
    const zero = await new OpenAIAdapter({ apiKey: 'sk-test' }).complete(chatRequest);
    expect(zero.usage.thinkingTokens).toBe(0);
  });

  it('OpenAICompatibleAdapter: an endpoint that counts reasoning outside completion_tokens (xAI) is read by its total, so the output is whole', async () => {
    // xAI's docs' example: prompt 663, completion 50, reasoning 124, total 837.
    const xai = { prompt_tokens: 663, completion_tokens: 50, total_tokens: 837, completion_tokens_details: { reasoning_tokens: 124 } };
    const adapter = () => new OpenAICompatibleAdapter({ baseURL: 'http://localhost:9/v1', apiKey: 'zz-key' });
    stubChat(xai, 'grok-4');
    const whole = await adapter().complete({ ...chatRequest, model: 'grok-4' });
    expect(whole.usage).toEqual({ inputTokens: 663, outputTokens: 174, thinkingTokens: 124 });
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      JSON.stringify({ choices: [], usage: xai }),
      '[DONE]',
    ]);
    const streamed = await adapter().stream({ ...chatRequest, model: 'grok-4' }, { onChunk: () => {} } as any);
    expect(streamed.usage).toEqual({ inputTokens: 663, outputTokens: 174, thinkingTokens: 124 });
    // A total that fits neither sum, or none, is OpenAI's shape, as before.
    stubChat({ prompt_tokens: 100, completion_tokens: 60, total_tokens: 999, completion_tokens_details: { reasoning_tokens: 40 } }, 'zz-model');
    expect((await adapter().complete({ ...chatRequest, model: 'zz-model' })).usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    stubChat({ prompt_tokens: 100, completion_tokens: 60, completion_tokens_details: { reasoning_tokens: 40 } }, 'zz-model');
    expect((await adapter().complete({ ...chatRequest, model: 'zz-model' })).usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
  });

  it('OpenAIResponsesAPIAdapter: response.incomplete carries the count too', async () => {
    stubFetchWithSseLines([
      '{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_r","role":"assistant","status":"incomplete","content":[{"type":"output_text","text":"ok"}]}}',
      '{"type":"response.incomplete","response":{"id":"resp_r","model":"gpt-5.6-sol","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[],"usage":{"input_tokens":100,"output_tokens":60,"total_tokens":160,"output_tokens_details":{"reasoning_tokens":40}}}}',
    ]);
    const streamed = await new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' }).stream({ model: 'gpt-5.6-sol', messages: [], maxTokens: 10 }, { onChunk: () => {} } as any);
    expect(streamed.usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
  });

  it('a reported zero is zero, an absent count stays absent, and a non-number is no count, on every path', async () => {
    const compatible = () => new OpenAICompatibleAdapter({ baseURL: 'http://localhost:9/v1', apiKey: 'zz-key' });
    const chatOf = (details: unknown) => ({ prompt_tokens: 100, completion_tokens: 60, total_tokens: 160, ...(details === undefined ? {} : { completion_tokens_details: details }) });
    const chatStream = (usage: unknown) => stubFetchWithSseLines(['{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}', JSON.stringify({ choices: [], usage }), '[DONE]']);
    const paths: Array<[string, (details: unknown) => Promise<{ usage: Record<string, unknown> }>]> = [
      ['OpenAI whole', async (d) => { stubChat(chatOf(d), 'gpt-5.6-sol'); return new OpenAIAdapter({ apiKey: 'sk-test' }).complete(chatRequest); }],
      ['OpenAI stream', async (d) => { chatStream(chatOf(d)); return new OpenAIAdapter({ apiKey: 'sk-test' }).stream(chatRequest, { onChunk: () => {} } as any); }],
      ['compatible whole', async (d) => { stubChat(chatOf(d), 'zz-model'); return compatible().complete({ ...chatRequest, model: 'zz-model' }); }],
      ['compatible stream', async (d) => { chatStream(chatOf(d)); return compatible().stream({ ...chatRequest, model: 'zz-model' }, { onChunk: () => {} } as any); }],
      ['OpenRouter whole', async (d) => { stubChat(chatOf(d), 'openai/gpt-5.6-sol'); return new OpenRouterAdapter({ apiKey: 'or-test' }).complete({ ...chatRequest, model: 'openai/gpt-5.6-sol' }); }],
      ['OpenRouter stream', async (d) => { chatStream(chatOf(d)); return new OpenRouterAdapter({ apiKey: 'or-test' }).stream({ ...chatRequest, model: 'openai/gpt-5.6-sol' }, { onChunk: () => {} } as any); }],
      ['Responses stream', async (d) => {
        stubFetchWithSseLines([
          '{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_r","role":"assistant","status":"completed","content":[{"type":"output_text","text":"ok"}]}}',
          JSON.stringify({ type: 'response.completed', response: { id: 'resp_r', model: 'gpt-5.6-sol', status: 'completed', output: [], usage: { input_tokens: 100, output_tokens: 60, total_tokens: 160, ...(d === undefined ? {} : { output_tokens_details: d }) } } }),
        ]);
        return new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' }).stream({ model: 'gpt-5.6-sol', messages: [], maxTokens: 10 }, { onChunk: () => {} } as any);
      }],
      ['Responses whole', async (d) => {
        vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
          id: 'resp_r', model: 'gpt-5.6-sol', status: 'completed',
          output: [{ type: 'message', id: 'msg_r', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }],
          usage: { input_tokens: 100, output_tokens: 60, total_tokens: 160, ...(d === undefined ? {} : { output_tokens_details: d }) },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })));
        return new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' }).complete({ model: 'gpt-5.6-sol', messages: [], maxTokens: 10 });
      }],
    ];
    expect(paths.map(([name]) => name)).toHaveLength(8);
    for (const [name, run] of paths) {
      expect((await run({ reasoning_tokens: 0 })).usage.thinkingTokens, `${name}: zero`).toBe(0);
      expect('thinkingTokens' in (await run(undefined)).usage, `${name}: absent`).toBe(false);
      expect('thinkingTokens' in (await run({ reasoning_tokens: '40' })).usage, `${name}: a string`).toBe(false);
    }
  });
});

describe('the xAI shape without a total, and the field when no count was reported', () => {
  const compatible = () => new OpenAICompatibleAdapter({ baseURL: 'http://localhost:9/v1', apiKey: 'zz-key' });
  const request = { ...chatRequest, model: 'zz-model' };

  it('a reasoning count larger than the completion cannot be inside it: folded, whole and stream, with no total', async () => {
    const usage = { prompt_tokens: 663, completion_tokens: 50, completion_tokens_details: { reasoning_tokens: 124 } };
    stubChat(usage, 'zz-model');
    expect((await compatible().complete(request)).usage).toEqual({ inputTokens: 663, outputTokens: 174, thinkingTokens: 124 });
    stubFetchWithSseLines(['{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}', JSON.stringify({ choices: [], usage }), '[DONE]']);
    expect((await compatible().stream(request, { onChunk: () => {} } as any)).usage).toEqual({ inputTokens: 663, outputTokens: 174, thinkingTokens: 124 });
  });

  it('a total of prompt + completion + reasoning folds, even where the reasoning is smaller than the completion', async () => {
    const usage = { prompt_tokens: 100, completion_tokens: 60, total_tokens: 200, completion_tokens_details: { reasoning_tokens: 40 } };
    stubChat(usage, 'zz-model');
    expect((await compatible().complete(request)).usage).toEqual({ inputTokens: 100, outputTokens: 100, thinkingTokens: 40 });
    stubFetchWithSseLines(['{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}', JSON.stringify({ choices: [], usage }), '[DONE]']);
    expect((await compatible().stream(request, { onChunk: () => {} } as any)).usage).toEqual({ inputTokens: 100, outputTokens: 100, thinkingTokens: 40 });
  });

  it('Membrane.complete(): a null thinkingTokens from an adapter is no count, so no property', async () => {
    const adapter = {
      name: 'zz-null', usageCacheConvention: 'cache-inclusive',
      complete: async () => ({ content: [{ type: 'text', text: 'ok' }], stopReason: 'end_turn', model: 'zz-model', usage: { inputTokens: 100, outputTokens: 60, thinkingTokens: null } }),
      stream: async () => { throw new Error('not streamed'); },
    } as any;
    const normalized = { config: { model: 'zz-model', maxTokens: 10 }, messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }] } as any;
    const response = await new Membrane(adapter).complete(normalized);
    expect('thinkingTokens' in response.usage).toBe(false);
    expect('thinkingTokens' in response.details.usage).toBe(false);
  });

  it('no completion_tokens: no output count to hold a reasoning count, so neither is published', async () => {
    const usage = { prompt_tokens: 100, completion_tokens_details: { reasoning_tokens: 20 } };
    stubChat(usage, 'zz-model');
    const whole = await compatible().complete(request);
    expect(whole.usage.outputTokens).toBe(0);
    expect('thinkingTokens' in whole.usage).toBe(false);
    stubFetchWithSseLines(['{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}', JSON.stringify({ choices: [], usage }), '[DONE]']);
    const streamed = await compatible().stream(request, { onChunk: () => {} } as any);
    expect(streamed.usage.outputTokens).toBe(0);
    expect('thinkingTokens' in streamed.usage).toBe(false);
  });

  it('a total of prompt + completion says OpenAI\'s shape, even where the reasoning count is larger than the completion', async () => {
    stubChat({ prompt_tokens: 100, completion_tokens: 10, total_tokens: 110, completion_tokens_details: { reasoning_tokens: 12 } }, 'zz-model');
    expect((await compatible().complete(request)).usage).toEqual({ inputTokens: 100, outputTokens: 10, thinkingTokens: 12 });
  });

  it('OpenAI and OpenRouter read xAI\'s shape through the same rule, whole and stream', async () => {
    const xai = { prompt_tokens: 663, completion_tokens: 50, total_tokens: 837, completion_tokens_details: { reasoning_tokens: 124 } };
    const want = { inputTokens: 663, outputTokens: 174, thinkingTokens: 124 };
    const sse = () => stubFetchWithSseLines(['{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}', JSON.stringify({ choices: [], usage: xai }), '[DONE]']);
    stubChat(xai);
    expect((await new OpenAIAdapter({ apiKey: 'sk-test' }).complete(chatRequest)).usage).toEqual(want);
    sse();
    expect((await new OpenAIAdapter({ apiKey: 'sk-test' }).stream(chatRequest, { onChunk: () => {} } as any)).usage).toEqual(want);
    const routed = { ...chatRequest, model: 'openai/gpt-5.6-sol' };
    stubChat(xai, 'openai/gpt-5.6-sol');
    expect((await new OpenRouterAdapter({ apiKey: 'or-test' }).complete(routed)).usage).toMatchObject(want);
    sse();
    expect((await new OpenRouterAdapter({ apiKey: 'or-test' }).stream(routed, { onChunk: () => {} } as any)).usage).toMatchObject(want);
  });

  it('a total that fits neither sum, with the reasoning inside the completion, stays OpenAI\'s shape', async () => {
    stubChat({ prompt_tokens: 100, completion_tokens: 60, total_tokens: 999, completion_tokens_details: { reasoning_tokens: 40 } }, 'zz-model');
    expect((await compatible().complete(request)).usage).toEqual({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
  });

  it('Membrane.complete(): no reported count, no thinkingTokens property, in usage and in details.usage', async () => {
    stubChat({ prompt_tokens: 100, completion_tokens: 60, total_tokens: 160 }, 'zz-model');
    const normalized = { config: { model: 'zz-model', maxTokens: 10 }, messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }] } as any;
    const response = await new Membrane(compatible()).complete(normalized);
    expect('thinkingTokens' in response.usage).toBe(false);
    expect('thinkingTokens' in response.details.usage).toBe(false);
    stubChat(chatUsage, 'zz-model');
    const reported = await new Membrane(compatible()).complete(normalized);
    expect(reported.usage.thinkingTokens).toBe(40);
    expect(reported.details.usage.thinkingTokens).toBe(40);
  });
});
