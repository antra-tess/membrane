/**
 * OpenRouter reports what it charged for a call as `usage.cost` (credits,
 * USD), on every response and on the stream's terminal usage chunk, with no
 * request parameter (#277). The adapter carries it as `usage.reportedCost`,
 * beside the table's `estimatedCost`, through to the response's usage.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpenRouterAdapter } from '../../src/providers/openrouter.js';
import { Membrane } from '../../src/membrane.js';
import { stubFetchWithSseLines } from '../helpers/sse-fixtures.js';

afterEach(() => { vi.unstubAllGlobals(); });

const MODEL = 'openai/gpt-5.6-sol';
const request = { model: MODEL, maxTokens: 10, messages: [{ role: 'user', content: 'hi' }] } as any;
const adapter = () => new OpenRouterAdapter({ apiKey: 'or-test' });

function stubWhole(usage: unknown): void {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
    id: 'gen_r', object: 'chat.completion', model: MODEL,
    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    usage,
  }), { status: 200, headers: { 'Content-Type': 'application/json' } })));
}
function stubStream(usage: unknown): void {
  stubFetchWithSseLines(['{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}', JSON.stringify({ choices: [], usage }), '[DONE]']);
}
const base = { prompt_tokens: 100, completion_tokens: 60, total_tokens: 160 };

describe('OpenRouter usage.cost reaches usage.reportedCost', () => {
  it('on a whole response and on the stream, as the number OpenRouter sent', async () => {
    stubWhole({ ...base, cost: 0.0123 });
    expect((await adapter().complete(request)).usage.reportedCost).toBe(0.0123);
    stubStream({ ...base, cost: 0.0123 });
    expect((await adapter().stream(request, { onChunk: () => {} } as any)).usage.reportedCost).toBe(0.0123);
  });

  it('a reported zero is zero, an absent figure stays absent, a non-number is no figure', async () => {
    stubWhole({ ...base, cost: 0 });
    expect((await adapter().complete(request)).usage.reportedCost).toBe(0);
    stubWhole(base);
    expect('reportedCost' in (await adapter().complete(request)).usage).toBe(false);
    stubWhole({ ...base, cost: '0.0123' });
    expect('reportedCost' in (await adapter().complete(request)).usage).toBe(false);
    stubStream(base);
    expect('reportedCost' in (await adapter().stream(request, { onChunk: () => {} } as any)).usage).toBe(false);
  });

  it('Membrane carries it into usage and details.usage, beside the table\'s estimate', async () => {
    stubWhole({ ...base, cost: 0.0123 });
    const normalized = { config: { model: MODEL, maxTokens: 10 }, messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }] } as any;
    const response = await new Membrane(adapter()).complete(normalized);
    expect(response.usage.reportedCost).toBe(0.0123);
    expect(response.details.usage.reportedCost).toBe(0.0123);
    stubWhole(base);
    const none = await new Membrane(adapter()).complete(normalized);
    expect('reportedCost' in none.usage).toBe(false);
    expect('reportedCost' in none.details.usage).toBe(false);
  });
});
