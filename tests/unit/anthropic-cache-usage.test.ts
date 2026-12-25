import { describe, expect, it } from 'vitest';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';

function fakeStream(events: unknown[]) {
  return {
    controller: { abort() { } },
    [Symbol.asyncIterator]() {
      let index = 0;
      return {
        async next() {
          return index < events.length
            ? { value: events[index++], done: false }
            : { value: undefined, done: true };
        },
      };
    },
  };
}

describe('AnthropicAdapter streaming usage metadata', () => {
  it('preserves authoritative cache-write TTL buckets for downstream billing', async () => {
    const adapter = new AnthropicAdapter({ apiKey: 'sk-test' });
    (adapter as any).client = {
      withOptions() { return this; },
      messages: {
        stream: async () => fakeStream([
          {
            type: 'message_start',
            message: {
              model: 'claude-fable-5',
              usage: {
                input_tokens: 2,
                cache_creation_input_tokens: 336_010,
                cache_read_input_tokens: 0,
                cache_creation: {
                  ephemeral_5m_input_tokens: 0,
                  ephemeral_1h_input_tokens: 336_010,
                },
                service_tier: 'standard',
                inference_geo: 'global',
              },
            },
          },
          { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
          { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'done' } },
          { type: 'content_block_stop', index: 0 },
          {
            type: 'message_delta',
            delta: { stop_reason: 'end_turn' },
            usage: { output_tokens: 10, cache_creation_input_tokens: 336_010 },
          },
        ]),
      },
    };

    const response = await adapter.stream(
      {
        model: 'claude-fable-5',
        messages: [{ role: 'user', content: 'hi' } as any],
        maxTokens: 100,
      } as any,
      { onChunk: () => {} },
    );

    expect(response.usage).toMatchObject({
      cacheCreationTokens: 336_010,
      cacheCreation1hTokens: 336_010,
    });
    expect((response.raw as any).usage).toMatchObject({
      cache_creation_input_tokens: 336_010,
      cache_creation: {
        ephemeral_5m_input_tokens: 0,
        ephemeral_1h_input_tokens: 336_010,
      },
      service_tier: 'standard',
      inference_geo: 'global',
    });
  });
});

describe('AnthropicAdapter non-streaming usage metadata', () => {
  const request = {
    model: 'claude-fable-5',
    messages: [{ role: 'user', content: 'hi' } as any],
    maxTokens: 100,
  } as any;

  function adapterReturning(usage: Record<string, unknown>) {
    const adapter = new AnthropicAdapter({ apiKey: 'sk-test', cacheKeepalive: { enabled: false } });
    (adapter as any).client = {
      messages: {
        create: async () => ({
          id: 'msg_1',
          model: 'claude-fable-5',
          content: [{ type: 'text', text: 'done' }],
          stop_reason: 'end_turn',
          stop_sequence: null,
          usage,
        }),
      },
    };
    return adapter;
  }

  it('carries the 1-hour share of cache writes into normalized usage', async () => {
    const response = await adapterReturning({
      input_tokens: 2,
      output_tokens: 10,
      cache_creation_input_tokens: 5_000,
      cache_read_input_tokens: 0,
      cache_creation: { ephemeral_5m_input_tokens: 1_000, ephemeral_1h_input_tokens: 4_000 },
    }).complete(request);
    expect(response.usage).toMatchObject({ cacheCreationTokens: 5_000, cacheCreation1hTokens: 4_000 });
  });

  it('leaves the split unknown when the provider reports no breakdown', async () => {
    const response = await adapterReturning({
      input_tokens: 2,
      output_tokens: 10,
      cache_creation_input_tokens: 5_000,
      cache_read_input_tokens: 0,
    }).complete(request);
    expect(response.usage.cacheCreationTokens).toBe(5_000);
    expect('cacheCreation1hTokens' in response.usage).toBe(false);
  });
});

describe('AnthropicAdapter reads the thinking count (usage.output_tokens_details.thinking_tokens), inside output_tokens', () => {
  const stream = (events: unknown[]) => ({ withOptions() { return this; }, messages: { stream: async () => fakeStream(events) } });
  const request = { model: 'claude-fable-5', messages: [{ role: 'user', content: 'hi' } as any], maxTokens: 100 } as any;

  it('whole response: the count where it is reported, no field where it isn\'t', async () => {
    const whole = async (usage: Record<string, unknown>) => {
      const adapter = new AnthropicAdapter({ apiKey: 'sk-test', cacheKeepalive: { enabled: false } });
      (adapter as any).client = { messages: { create: async () => ({ id: 'msg_1', model: 'claude-fable-5', content: [{ type: 'text', text: 'done' }], stop_reason: 'end_turn', stop_sequence: null, usage }) } };
      return adapter.complete(request);
    };
    const reported = await whole({ input_tokens: 100, output_tokens: 60, output_tokens_details: { thinking_tokens: 40 } });
    expect(reported.usage).toMatchObject({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    const zero = await whole({ input_tokens: 100, output_tokens: 60, output_tokens_details: { thinking_tokens: 0 } });
    expect(zero.usage.thinkingTokens).toBe(0);
    for (const usage of [{ input_tokens: 100, output_tokens: 60 }, { input_tokens: 100, output_tokens: 60, output_tokens_details: null }, { input_tokens: 100, output_tokens: 60, output_tokens_details: { thinking_tokens: '40' } }]) {
      expect('thinkingTokens' in (await whole(usage)).usage).toBe(false);
    }
  });

  it('stream: the count on message_delta', async () => {
    const streamed = async (deltaUsage: Record<string, unknown>) => {
      const adapter = new AnthropicAdapter({ apiKey: 'sk-test' });
      (adapter as any).client = stream([
        { type: 'message_start', message: { model: 'claude-fable-5', usage: { input_tokens: 100, output_tokens: 1 } } },
        { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
        { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'done' } },
        { type: 'content_block_stop', index: 0 },
        { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: deltaUsage },
      ]);
      return adapter.stream(request, { onChunk: () => {} } as any);
    };
    const reported = await streamed({ output_tokens: 60, output_tokens_details: { thinking_tokens: 40 } });
    expect(reported.usage).toMatchObject({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    expect((reported.raw as { usage: { output_tokens_details?: unknown } }).usage.output_tokens_details).toEqual({ thinking_tokens: 40 });
    const zero = await streamed({ output_tokens: 60, output_tokens_details: { thinking_tokens: 0 } });
    expect(zero.usage.thinkingTokens).toBe(0);
    expect((zero.raw as { usage: { output_tokens_details?: unknown } }).usage.output_tokens_details).toEqual({ thinking_tokens: 0 });
    const absent = await streamed({ output_tokens: 60 });
    expect('thinkingTokens' in absent.usage).toBe(false);
    expect('output_tokens_details' in (absent.raw as { usage: object }).usage).toBe(false);
  });
});
