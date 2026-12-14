import { describe, expect, it } from 'vitest';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';

// A server-side fallback's usage: the requested model refused, a fallback answered.
// The top level counts only the answering attempt; both were billed.
const refused = {
  type: 'message', model: 'claude-opus-5-5', input_tokens: 4, output_tokens: 0, cache_read_input_tokens: 0,
  cache_creation_input_tokens: 866_775, cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: 866_775 },
};
const answered = {
  type: 'fallback_message', model: 'claude-opus-5', input_tokens: 2, output_tokens: 400, cache_read_input_tokens: 0,
  cache_creation_input_tokens: 866_417, cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: 866_417 },
};
const fallbackUsage = {
  input_tokens: 2, output_tokens: 400, cache_creation_input_tokens: 866_417, cache_read_input_tokens: 0,
  cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: 866_417 },
  iterations: [refused, answered],
};
const SUMMED = { inputTokens: 6, outputTokens: 400, cacheCreationTokens: 1_733_192, cacheCreation1hTokens: 1_733_192, cacheReadTokens: 0 };

function fakeStream(events: unknown[]) {
  return {
    controller: { abort() { } },
    [Symbol.asyncIterator]() {
      let index = 0;
      return { async next() { return index < events.length ? { value: events[index++], done: false } : { value: undefined, done: true }; } };
    },
  };
}

function adapterAnswering(message: Record<string, unknown>, deltaUsage: Record<string, unknown>) {
  const adapter = new AnthropicAdapter({ apiKey: 'sk-test' });
  (adapter as any).client = {
    withOptions() { return this; },
    messages: {
      create: async () => ({ id: 'msg_1', type: 'message', role: 'assistant', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', stop_sequence: null, ...message }),
      stream: async () => fakeStream([
        { type: 'message_start', message: { model: 'claude-opus-5-5', usage: { input_tokens: 2, cache_creation_input_tokens: 0, cache_read_input_tokens: 0 } } },
        { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
        { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
        { type: 'content_block_stop', index: 0 },
        { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: deltaUsage },
      ]),
    },
  };
  return adapter;
}

const request = { model: 'claude-opus-5-5', messages: [{ role: 'user', content: 'hi' } as any], maxTokens: 100 } as any;

describe('a server-side fallback\'s usage.iterations', () => {
  it('complete(): usage is the sum of every attempt, and the model the one that answered', async () => {
    const response = await adapterAnswering({ model: 'claude-opus-5', usage: fallbackUsage }, {}).complete(request);
    expect(response.usage).toEqual(SUMMED);
    expect(response.model).toBe('claude-opus-5');
    expect((response.raw as any).usage).toMatchObject({ input_tokens: 6, cache_creation_input_tokens: 1_733_192, iterations: [refused, answered] });
  });

  it('stream(): the same, from message_delta', async () => {
    const response = await adapterAnswering({}, { output_tokens: 400, cache_creation_input_tokens: 866_417, cache_read_input_tokens: 0,
      cache_creation: fallbackUsage.cache_creation, iterations: [refused, answered] }).stream(request, { onChunk: () => {} });
    expect(response.usage).toEqual(SUMMED);
    expect(response.model).toBe('claude-opus-5');
    expect((response.raw as any).usage).toMatchObject({ input_tokens: 6, output_tokens: 400, cache_creation_input_tokens: 1_733_192,
      cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: 1_733_192 }, iterations: [refused, answered] });
  });

  it('leaves a usage with one attempt, or none, as it is', async () => {
    const one = { input_tokens: 2, output_tokens: 88, cache_creation_input_tokens: 932, cache_read_input_tokens: 877_464, iterations: [{ ...answered, output_tokens: 88 }] };
    const single = await adapterAnswering({ model: 'claude-opus-5', usage: one }, {}).complete(request);
    expect(single.usage).toMatchObject({ inputTokens: 2, outputTokens: 88, cacheCreationTokens: 932, cacheReadTokens: 877_464 });
    expect((single.raw as any).usage).toBe(one);
    const plain = await adapterAnswering({ model: 'claude-opus-5-5', usage: { input_tokens: 10, output_tokens: 5 } }, {}).complete(request);
    expect(plain.usage).toMatchObject({ inputTokens: 10, outputTokens: 5 });
    expect(plain.model).toBe('claude-opus-5-5');
  });
});
