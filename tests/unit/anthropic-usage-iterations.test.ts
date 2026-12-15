import { expect, it } from 'vitest';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';

// The requested model declined after some output, and a fallback answered. The top-level counts are the answering attempt's.
const declined = { type: 'message', model: 'claude-opus-5-5', input_tokens: 535, output_tokens: 12, cache_read_input_tokens: 900, cache_creation_input_tokens: 0 };
const answered = { type: 'fallback_message', model: 'claude-opus-5', input_tokens: 412, output_tokens: 264, cache_read_input_tokens: 0, cache_creation_input_tokens: 880 };

async function streamed(deltaUsage: Record<string, unknown>) {
  const events = [
    { type: 'message_start', message: { model: declined.model, usage: { input_tokens: 535, cache_creation_input_tokens: 0, cache_read_input_tokens: 900 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: deltaUsage },
  ];
  const adapter = new AnthropicAdapter({ apiKey: 'sk-test' });
  (adapter as any).client = {
    withOptions() { return this; },
    messages: { stream: async () => ({ controller: { abort() {} }, async *[Symbol.asyncIterator]() { yield* events; } }) },
  };
  return adapter.stream({ model: declined.model, messages: [{ role: 'user', content: 'hi' } as any], maxTokens: 100 } as any, { onChunk: () => {} });
}

it("a stream a server-side fallback took over reports the answering attempt's model and usage, and keeps every attempt in raw", async () => {
  const { type: _type, model: _model, input_tokens: _input, ...counts } = answered;
  const response = await streamed({ ...counts, iterations: [declined, answered] });
  expect(response.model).toBe('claude-opus-5');
  expect(response.usage).toMatchObject({ inputTokens: 412, outputTokens: 264, cacheCreationTokens: 880, cacheReadTokens: 0 });
  expect((response.raw as any).usage).toMatchObject({ input_tokens: 412, iterations: [declined, answered] });
});

it("a stream with no fallback keeps message_start's model and input", async () => {
  const response = await streamed({ output_tokens: 7, iterations: [{ ...declined, output_tokens: 7 }] });
  expect(response.model).toBe('claude-opus-5-5');
  expect(response.usage).toMatchObject({ inputTokens: 535, outputTokens: 7, cacheReadTokens: 900 });
});
