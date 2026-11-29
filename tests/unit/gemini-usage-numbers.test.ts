/**
 * A usageMetadata count is a finite number or it isn't a count (#283). A count
 * written as a string used to be concatenated into outputTokens / inputTokens
 * and flow on as a string.
 */
import { describe, it, expect, afterEach, vi } from 'vitest';
import { GeminiAdapter } from '../../src/providers/gemini.js';
import { Membrane } from '../../src/membrane.js';
import type { NormalizedRequest, NormalizedResponse } from '../../src/types/index.js';

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
  vi.restoreAllMocks();
});

function stubComplete(usageMetadata: unknown): void {
  globalThis.fetch = (async () => new Response(
    JSON.stringify({ candidates: [{ content: { parts: [{ text: 'ok' }] }, finishReason: 'STOP' }], usageMetadata, modelVersion: 'gemini-3.5-flash-lite' }),
    { status: 200, headers: { 'content-type': 'application/json' } },
  )) as typeof globalThis.fetch;
}

function stubStream(usageMetadata: unknown): void {
  const frames = [
    `data: ${JSON.stringify({ candidates: [{ content: { parts: [{ text: 'ok' }] } }] })}\n\n`,
    `data: ${JSON.stringify({ candidates: [{ finishReason: 'STOP' }], usageMetadata, modelVersion: 'gemini-3.5-flash-lite' })}\n\n`,
  ];
  globalThis.fetch = (async () => new Response(
    new ReadableStream({ start(controller) { for (const f of frames) controller.enqueue(new TextEncoder().encode(f)); controller.close(); } }),
    { status: 200, headers: { 'content-type': 'text/event-stream' } },
  )) as typeof globalThis.fetch;
}

const REQUEST = {
  config: { model: 'gemini-3.5-flash-lite', maxTokens: 64 },
  messages: [{ role: 'user', content: [{ type: 'text', text: 'zz-prompt' }] }],
} as unknown as NormalizedRequest;

const membrane = () => new Membrane(new GeminiAdapter({ apiKey: 'zz-key-not-used' }));

const cases: Array<[string, Record<string, unknown>, { input: number; output: number; thinking: number | undefined; cacheRead: number }]> = [
  ['thoughtsTokenCount as a string is no count: output is the candidates alone, no thinkingTokens',
    { promptTokenCount: 100, candidatesTokenCount: 50, thoughtsTokenCount: '124', totalTokenCount: 274 },
    { input: 100, output: 50, thinking: undefined, cacheRead: 0 }],
  ['promptTokenCount as a string is no count: input is 0, not "1000"',
    { promptTokenCount: '100', candidatesTokenCount: 50, totalTokenCount: 150 },
    { input: 0, output: 50, thinking: undefined, cacheRead: 0 }],
  ['candidatesTokenCount and cachedContentTokenCount as strings are no counts: output 0, not "500"',
    { promptTokenCount: 100, candidatesTokenCount: '50', cachedContentTokenCount: '30', totalTokenCount: 150 },
    { input: 100, output: 0, thinking: undefined, cacheRead: 0 }],
  ['numbers are read as before',
    { promptTokenCount: 100, candidatesTokenCount: 50, thoughtsTokenCount: 124, totalTokenCount: 274 },
    { input: 100, output: 174, thinking: 124, cacheRead: 0 }],
];

for (const [name, usageMetadata, want] of cases) {
  describe(name, () => {
    it('on complete()', async () => {
      vi.spyOn(console, 'warn').mockImplementation(() => {});
      stubComplete(usageMetadata);
      const response = await membrane().complete(REQUEST);
      expect(response.usage.inputTokens).toBe(want.input);
      expect(response.usage.outputTokens).toBe(want.output);
      expect(response.details.usage.thinkingTokens).toBe(want.thinking);
      expect(response.details.usage.cacheReadTokens).toBe(want.cacheRead);
    });

    it('on stream()', async () => {
      vi.spyOn(console, 'warn').mockImplementation(() => {});
      stubStream(usageMetadata);
      const response = await membrane().stream(REQUEST) as NormalizedResponse;
      expect(response.usage.inputTokens).toBe(want.input);
      expect(response.usage.outputTokens).toBe(want.output);
      expect(response.details.usage.thinkingTokens).toBe(want.thinking);
      expect(response.details.usage.cacheReadTokens).toBe(want.cacheRead);
    });
  });
}

it('a count that is no number is not quietly reconciled: the total is checked against the numbers read', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
  stubComplete({ promptTokenCount: 100, candidatesTokenCount: 50, thoughtsTokenCount: '124', totalTokenCount: 274 });
  await membrane().complete(REQUEST);
  expect(warn).toHaveBeenCalledTimes(1);
  expect(String(warn.mock.calls[0][0])).toContain('thoughtsTokenCount(0)');
  expect(String(warn.mock.calls[0][0])).toContain('totalTokenCount = 274');
});
