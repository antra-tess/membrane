import { expect, it } from 'vitest';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';

// The requested model declined after some output, having written its prompt cache, and a fallback answered.
const oneHourWrite = (tokens: number) => ({ cache_creation_input_tokens: tokens, cache_creation: { ephemeral_5m_input_tokens: 0, ephemeral_1h_input_tokens: tokens } });
const declined = { type: 'message', model: 'claude-opus-5-5', input_tokens: 535, output_tokens: 12, cache_read_input_tokens: 900, ...oneHourWrite(880) };
const answered = { type: 'fallback_message', model: 'claude-opus-5', input_tokens: 412, output_tokens: 264, cache_read_input_tokens: 0, ...oneHourWrite(640) };

const text = { type: 'text', text: '' };
const boundary = { type: 'fallback', from: { model: declined.model }, to: { model: answered.model }, trigger: { type: 'refusal', category: null } };

async function streamed(deltaUsage: Record<string, unknown>, start: Record<string, unknown> = declined, content: unknown[] = [text, boundary, text]) {
  const { type: _type, model, ...startUsage } = start;
  const events = [
    { type: 'message_start', message: { model, usage: startUsage } },
    ...content.flatMap((content_block, index) => [{ type: 'content_block_start', index, content_block }, { type: 'content_block_stop', index }]),
    { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: deltaUsage },
  ];
  const adapter = new AnthropicAdapter({ apiKey: 'sk-test' });
  (adapter as any).client = {
    withOptions() { return this; },
    messages: { stream: async () => ({ controller: { abort() {} }, async *[Symbol.asyncIterator]() { yield* events; } }) },
  };
  return adapter.stream({ model, messages: [{ role: 'user', content: 'hi' } as any], maxTokens: 100 } as any, { onChunk: () => {} });
}

it("after two fallbacks, of which the first declined too, a stream reports the second's model and counts, and keeps every attempt in raw", async () => {
  const between = { ...answered, model: 'claude-sonnet-5-5', input_tokens: 390, output_tokens: 9, ...oneHourWrite(610) };
  const iterations = [declined, between, answered];
  const delta = { input_tokens: 412, output_tokens: 264, cache_creation_input_tokens: null, cache_read_input_tokens: null, iterations };
  const response = await streamed(delta);
  expect(response.model).toBe('claude-opus-5');
  expect(response.usage).toEqual({ inputTokens: 412, outputTokens: 264, cacheCreationTokens: 640, cacheCreation1hTokens: 640, cacheReadTokens: 0 });
  expect((response.raw as any).usage).toMatchObject({ input_tokens: 412, ...oneHourWrite(640), iterations });
});

it("the declined attempt's one-hour share isn't reported for an answering attempt that gives none", async () => {
  const unsplit = { ...answered, cache_creation_input_tokens: 880, cache_creation: null };
  const response = await streamed({ output_tokens: 264, cache_creation_input_tokens: 880, iterations: [declined, unsplit] });
  expect(response.usage).toEqual({ inputTokens: 412, outputTokens: 264, cacheCreationTokens: 880, cacheReadTokens: 0 });
});

it("the delta's own counts go before those of the last of several entries, whose one-hour share then says nothing about them", async () => {
  const last = { ...answered, input_tokens: 1348, output_tokens: 4, ...oneHourWrite(60) };
  const delta = { input_tokens: 412, output_tokens: 268, cache_creation_input_tokens: 700, cache_read_input_tokens: 640, iterations: [declined, answered, last] };
  const response = await streamed(delta);
  expect(response.usage).toEqual({ inputTokens: 412, outputTokens: 268, cacheCreationTokens: 700, cacheReadTokens: 640 });
});

it("a turn that began on the fallback model keeps message_start's one-hour share", async () => {
  const entry = { ...answered, cache_creation: null };
  const response = await streamed({ output_tokens: 264, cache_creation_input_tokens: 640, iterations: [entry] }, answered, [text]);
  expect(response.usage).toEqual({ inputTokens: 412, outputTokens: 264, cacheCreationTokens: 640, cacheCreation1hTokens: 640, cacheReadTokens: 0 });
});

it("a stream with no fallback keeps message_start's model and counts, though an advisor answered last", async () => {
  const advisor = { type: 'advisor_message', model: 'claude-fable-5-2', input_tokens: 823, output_tokens: 1612 };
  const response = await streamed({ output_tokens: 7, iterations: [{ ...declined, output_tokens: 7 }, advisor] }, declined, [text]);
  expect(response.model).toBe('claude-opus-5-5');
  expect(response.usage).toEqual({ inputTokens: 535, outputTokens: 7, cacheCreationTokens: 880, cacheCreation1hTokens: 880, cacheReadTokens: 900 });
});
