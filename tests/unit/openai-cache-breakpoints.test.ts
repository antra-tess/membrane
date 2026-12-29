import { describe, expect, it } from 'vitest';
import { computeCacheWireReceipt } from '../../src/cache-wire-receipt.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';

const BP = { mode: 'explicit' };
const options = { participantMode: 'multiuser' as const, assistantParticipant: 'Codex' };
const user = (text: string, cacheBreakpoint = false) => ({ participant: 'user', content: [{ type: 'text' as const, text }], ...(cacheBreakpoint ? { cacheBreakpoint } : {}) });
const build = (messages: any[], extra = {}) => new OpenAIResponsesFormatter().buildMessages(messages, { ...options, ...extra }).messages as any[];
const wire = async (messages: any[], model = 'gpt-5.6-sol', subscription = false) => {
  let sent: any;
  const adapter = new OpenAIResponsesAPIAdapter({
    apiKey: 'x', baseURL: 'http://127.0.0.1:9',
    ...(subscription ? { mode: 'subscription' as const, credentials: async () => ({ token: 't' }) } : {}),
  });
  await adapter.complete({ model, messages, maxTokens: 10 } as any, { onRequest: (body) => { sent = body; } }).catch(() => {});
  return sent;
};

describe('OpenAI cache breakpoints', () => {
  it('marks the message the caller marked', () => {
    const [first, second] = build([user('a', true), user('b')]);
    expect(first.content).toEqual([{ type: 'input_text', text: 'a', prompt_cache_breakpoint: BP }]);
    expect(second.content).toEqual([{ type: 'input_text', text: 'b' }]);
  });

  it('moves a marker off an assistant message, which OpenAI ignores, to the item before it', () => {
    const items = build([user('question'), { participant: 'Codex', content: [{ type: 'text', text: 'answer' }], cacheBreakpoint: true }, user('next')]);
    expect(items.map((i) => !!i.content[0].prompt_cache_breakpoint)).toEqual([true, false, false]);
  });

  it('marks a string tool output as a one-part array, past the reasoning and call after it', () => {
    const items = build([
      { participant: 'user', content: [{ type: 'tool_result', toolUseId: 'c1', content: 'seen' }] },
      { participant: 'Codex', content: [{ type: 'redacted_thinking', data: 'opaque' }, { type: 'tool_use', id: 'c2', name: 'look', input: {} }], cacheBreakpoint: true },
    ]);
    expect(items[0].output).toEqual([{ type: 'input_text', text: 'seen', prompt_cache_breakpoint: BP }]);
  });

  it('leaves the native item it marks unchanged', () => {
    const rawItem = { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'native' }] };
    const [item] = build([{ participant: 'user', content: [{ type: 'text', text: 'native', rawItem }], cacheBreakpoint: true }]);
    expect(item.content[0].prompt_cache_breakpoint).toEqual(BP);
    expect(rawItem.content[0]).toEqual({ type: 'input_text', text: 'native' });
  });

  it('adds none when caching is off or there is nothing to mark', () => {
    expect(build([user('a', true)], { promptCaching: false })[0].content[0]).not.toHaveProperty('prompt_cache_breakpoint');
    expect(build([{ participant: 'Codex', content: [{ type: 'text', text: 'only' }], cacheBreakpoint: true }])[0].content[0]).not.toHaveProperty('prompt_cache_breakpoint');
  });

  it('sends them only to API models that take them', async () => {
    const items = build([user('a', true), { participant: 'user', content: [{ type: 'tool_result', toolUseId: 'c', content: 'r' }], cacheBreakpoint: true }]);
    for (const [model, subscription, count] of [['gpt-5.6-sol', false, 2], ['gpt-6.3-astra', false, 2], ['gpt-6', false, 2],
      ['gpt-5.4', false, 0], ['gpt-5', false, 0], ['gpt-4.1', false, 0], ['o3', false, 0], ['gpt-5.6-sol', true, 0]] as const) {
      const body = await wire(items, model, subscription);
      expect([model, subscription, JSON.stringify(body).split('"prompt_cache_breakpoint"').length - 1]).toEqual([model, subscription, count]);
    }
  });

  it('receipts count each marker and tell a changed prefix from an unchanged one', () => {
    const call = (input: object) => ({ participant: 'Codex', content: [{ type: 'tool_use', id: 'c', name: 'look', input }] });
    const result = { participant: 'user', content: [{ type: 'tool_result', toolUseId: 'c', content: 'r' }], cacheBreakpoint: true };
    const hashes = (messages: any[]) => computeCacheWireReceipt({ messages: build(messages) }).markers.map((m) => m.prefixHash);
    const [a, b, none] = hashes([user('a', true), call({ at: 1 }), result]);
    const [a2, b2] = hashes([user('a', true), call({ at: 2 }), result]);
    expect(none).toBeUndefined();
    expect(a2).toBe(a);
    expect(b2).not.toBe(b);
  });
});
