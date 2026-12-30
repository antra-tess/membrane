import { afterEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { AnthropicAdapter, toAnthropicContent } from '../../src/providers/anthropic.js';
import { BedrockAdapter } from '../../src/providers/bedrock.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import { normalizeResponsesInput } from '../../src/providers/responses-input.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import { FidelityNotes } from '../../src/utils/fidelity.js';
import { capturedRequestBody, stubFetchWithSseLines } from '../helpers/sse-fixtures.js';
import type { ContentBlock, NormalizedMessage, NormalizedRequest, ProviderAdapter, RoundReport } from '../../src/types/index.js';
import type { PrefillFormatter } from '../../src/formatters/types.js';

/**
 * Anthropic and OpenAI each refuse a request holding a `redacted_thinking`
 * block the other made (#193): "Invalid `data` in `redacted_thinking` block"
 * and `invalid_encrypted_content`.
 */

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const ITEM = { type: 'reasoning', id: 'rs_1', summary: [], encrypted_content: 'openai-cipher' };
const OPENAI = { type: 'redacted_thinking', data: 'openai-cipher', itemId: 'rs_1', outputIndex: 0, rawItem: ITEM } as unknown as ContentBlock;
/** OpenAI's after an application edited its turn: context-manager takes `rawItem` off, which holds a stale id. */
const RELEASED = { type: 'redacted_thinking', data: 'openai-cipher', itemId: 'rs_1', outputIndex: 0 } as unknown as ContentBlock;
const REBUILT = { type: 'reasoning', encrypted_content: 'openai-cipher', summary: [] };
/** connectome-host's Codex import stores a compaction item this way. */
const COMPACTION = { type: 'compaction', id: 'cmp_1', encrypted_content: 'compact-cipher' };
const IMPORTED = { type: 'redacted_thinking', data: 'compact-cipher', rawItem: COMPACTION } as unknown as ContentBlock;
const ANTHROPIC = { type: 'redacted_thinking', data: 'anthropic-cipher' } as ContentBlock;
const text = (t: string): ContentBlock => ({ type: 'text', text: t });
const CALL: ContentBlock = { type: 'tool_use', id: 'call_1', name: 'get_time', input: {} };
const RESULT: ContentBlock = { type: 'tool_result', toolUseId: 'call_1', content: 'noon' };
const user = (...content: ContentBlock[]): NormalizedMessage => ({ participant: 'User', content });
const reply = (...content: ContentBlock[]): NormalizedMessage => ({ participant: 'Claude', content });

const anthropic = () => new AnthropicAdapter({ apiKey: 'test', cacheKeepalive: { enabled: false } });
const bedrock = () => new BedrockAdapter({ accessKeyId: 'test', secretAccessKey: 'test', region: 'us-west-2' });
const responses = () => new OpenAIResponsesAPIAdapter({ apiKey: 'test' });
const subscription = () => new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: () => ({ token: 'test' }) });

const ANTHROPIC_REPLY = [
  { type: 'message_start', message: { id: 'msg_1', model: 'claude-haiku-4-5', role: 'assistant', content: [], usage: { input_tokens: 1, output_tokens: 1 } } },
  { type: 'content_block_start', index: 0, content_block: ANTHROPIC },
  { type: 'content_block_stop', index: 0 },
  { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } },
  { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'from Claude' } },
  { type: 'content_block_stop', index: 1 },
  { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 2 } },
  { type: 'message_stop' },
];
const OPENAI_REPLY = [{ type: 'response.completed', response: {
  id: 'resp_1', model: 'gpt-5.4', status: 'completed', usage: { input_tokens: 1, output_tokens: 2 },
  output: [ITEM, { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'from GPT' }] }],
} }];

/** Runs one yielding call, and gives what was sent, what came back and the first round's report. */
async function call(adapter: ProviderAdapter, formatter: PrefillFormatter, answer: object[], messages: NormalizedMessage[]) {
  const fetched = stubFetchWithSseLines(answer.map((event) => JSON.stringify(event)));
  if (adapter instanceof AnthropicAdapter) {
    const sent = vi.fn(async () => ({
      controller: { abort() {} },
      async *[Symbol.asyncIterator]() { yield* structuredClone(answer); },
    }));
    const client: Record<string, unknown> = { messages: { stream: sent } };
    client.withOptions = () => client;
    (adapter as unknown as { client: unknown }).client = client;
    return { ...await run(adapter, formatter, messages), body: (sent.mock.calls as unknown as any[][])[0]![0] };
  }
  return { ...await run(adapter, formatter, messages), body: capturedRequestBody(fetched) as any };
}

async function run(adapter: ProviderAdapter, formatter: PrefillFormatter, messages: NormalizedMessage[]) {
  const request: NormalizedRequest = { messages, config: { model: adapter instanceof AnthropicAdapter ? 'claude-haiku-4-5' : 'gpt-5.4', maxTokens: 64 }, toolMode: 'native' };
  const stream = new Membrane(adapter, { formatter }).streamYielding(request);
  let round: RoundReport | undefined;
  let content: ContentBlock[] = [];
  for await (const event of stream) {
    if (event.type === 'usage' && event.round) round ??= event.round;
    if (event.type === 'complete') content = event.response.content;
    if (event.type === 'error') throw event.error;
  }
  return { round, content };
}

describe('a stored conversation that changes provider', () => {
  const stored = (content: ContentBlock[]) =>
    [user(text('hi')), reply(...JSON.parse(JSON.stringify(content))), user(text('again'))];

  it('from OpenAI to Anthropic leaves OpenAI\'s reasoning out and names its message', async () => {
    const first = await call(responses(), new OpenAIResponsesFormatter(), OPENAI_REPLY, [user(text('hi'))]);
    expect(first.content.map((block) => block.type)).toEqual(['redacted_thinking', 'text']);

    const { body, round } = await call(anthropic(), new NativeFormatter(), ANTHROPIC_REPLY, stored(first.content));
    expect(body.messages.map((m: any) => [m.role, m.content.map((b: any) => b.type)]))
      .toEqual([['user', ['text']], ['assistant', ['text']], ['user', ['text']]]);
    expect(round).toMatchObject({ altered: { messages: [1], injected: [] }, fidelity: 'established' });
  });

  it.each([
    ['API key, Responses formatter', responses, () => new OpenAIResponsesFormatter()],
    ['subscription, Responses formatter', subscription, () => new OpenAIResponsesFormatter()],
    ['subscription, native formatter', subscription, () => new NativeFormatter()],
  ] as const)('from Anthropic to OpenAI leaves Anthropic\'s reasoning out and names its message (%s)', async (_name, adapter, formatter) => {
    const first = await call(anthropic(), new NativeFormatter(), ANTHROPIC_REPLY, [user(text('hi'))]);
    expect(first.content).toEqual([ANTHROPIC, text('from Claude')]);

    const { body, round } = await call(adapter(), formatter(), OPENAI_REPLY, stored(first.content));
    expect(body.input.map((item: any) => item.type)).toEqual(['message', 'message', 'message']);
    expect(JSON.stringify(body)).not.toContain('anthropic-cipher');
    expect(round).toMatchObject({ altered: { messages: [1], injected: [] }, fidelity: 'established' });
  });

  it('from OpenAI to Anthropic leaves out reasoning whose `rawItem` an edit removed', async () => {
    const first = await call(responses(), new OpenAIResponsesFormatter(), OPENAI_REPLY, [user(text('hi'))]);
    const edited = first.content.map(({ rawItem: _released, ...block }: any) => block);
    expect(edited[0]).toEqual(RELEASED);

    const { body, round } = await call(anthropic(), new NativeFormatter(), ANTHROPIC_REPLY, stored(edited));
    expect(body.messages[1].content).toEqual([text('from GPT')]);
    expect(round!.altered.messages).toEqual([1]);
  });

  it.each([
    ['API key, Responses formatter', responses, () => new OpenAIResponsesFormatter()],
    ['subscription, Responses formatter', subscription, () => new OpenAIResponsesFormatter()],
    ['subscription, native formatter', subscription, () => new NativeFormatter()],
  ] as const)('staying on OpenAI still sends reasoning whose `rawItem` an edit removed (%s)', async (_name, adapter, formatter) => {
    const { body, round } = await call(adapter(), formatter(), OPENAI_REPLY, stored([RELEASED, text('from GPT, cut')]));
    expect(body.input.map((item: any) => item.type)).toEqual(['message', 'reasoning', 'message', 'message']);
    expect(body.input[1]).toEqual(REBUILT);
    expect(round!.altered.messages).toEqual([]);
  });

  it('and back again: each provider still gets its own reasoning', async () => {
    const history = [user(text('u0')), reply(OPENAI, text('a1')), user(text('u2')), reply(ANTHROPIC, text('a3')), user(text('u4'))];

    const toClaude = await call(anthropic(), new NativeFormatter(), ANTHROPIC_REPLY, history);
    expect(toClaude.body.messages[1].content).toEqual([text('a1')]);
    expect(toClaude.body.messages[3].content).toEqual([ANTHROPIC, text('a3')]);
    expect(toClaude.round!.altered.messages).toEqual([1]);

    const toOpenAI = await call(responses(), new OpenAIResponsesFormatter(), OPENAI_REPLY, history);
    expect(toOpenAI.body.input.filter((item: any) => item.type === 'reasoning')).toEqual([ITEM]);
    expect(toOpenAI.round!.altered.messages).toEqual([3]);
  });
});

describe.each([
  ['AnthropicAdapter', (request: unknown, heard: (block?: unknown) => void) => (anthropic() as any).buildRequest(request, heard)],
  ['BedrockAdapter', (request: unknown, heard: (block?: unknown) => void) => (bedrock() as any).buildRequest(request, undefined, heard)],
] as const)('%s, OpenAI\'s reasoning in an assistant turn', (_name, build) => {
  const history = (...content: unknown[]) => ({
    model: 'claude-haiku-4-5', maxTokens: 64,
    messages: [{ role: 'user', content: [text('hi')] }, { role: 'assistant', content }, { role: 'user', content: [text('again')] }],
  });

  it.each([
    ['as the adapter made it', OPENAI],
    ['with its `rawItem` removed', RELEASED],
    ['an imported compaction', IMPORTED],
  ])('is left out and reported, Anthropic\'s own kept (%s)', (_shape, theirs) => {
    const heard: unknown[] = [];
    const built = build(history(theirs, ANTHROPIC, text('hello')), (block) => heard.push(block));
    expect(built.messages[1].content).toEqual([ANTHROPIC, text('hello')]);
    expect(heard).toHaveLength(1);
    expect(heard[0]).toBe(theirs);
  });

  it('before a tool_use leaves the call first in its turn', () => {
    const built = build(history(OPENAI, CALL), () => {});
    expect(built.messages[1].content).toEqual([CALL]);
  });

  it('as the turn\'s only block leaves no empty turn', () => {
    const heard: unknown[] = [];
    const built = build(history(OPENAI), (block) => heard.push(block));
    expect(built.messages.map((m: { role: string }) => m.role)).toEqual(['user', 'user']);
    expect(heard).toContain(OPENAI);
  });

  it('as the final turn\'s only block is refused before sending, as an emptied final turn is', () => {
    const request = { ...history(OPENAI), messages: history(OPENAI).messages.slice(0, 2) };
    expect(() => build(request, () => {})).toThrow("would change the request's final role to user");
  });
});

it('toAnthropicContent leaves OpenAI\'s reasoning out and keeps Anthropic\'s', () => {
  expect(toAnthropicContent([OPENAI, RELEASED, IMPORTED, ANTHROPIC, text('hello')])).toEqual([ANTHROPIC, text('hello')]);
});

it.each([['as made', OPENAI], ['with its `rawItem` removed', RELEASED]])('a system change isn\'t placed before a turn that held only OpenAI\'s reasoning (%s)', async (_shape, theirs) => {
  const change: NormalizedMessage = { participant: 'System', content: [{ type: 'system_change', addSystem: ['s'] } as ContentBlock] };
  const { body } = await call(anthropic(), new NativeFormatter(), ANTHROPIC_REPLY,
    [user(text('u0')), change, reply(theirs), user(text('u2')), reply(text('a3')), user(text('u4'))]);
  expect(body.messages.map((m: { role: string }) => m.role)).toEqual(['user', 'user', 'system', 'assistant', 'user']);
});

describe('OpenAIResponsesFormatter, Anthropic\'s reasoning in an assistant turn', () => {
  const build = (...content: ContentBlock[]) => {
    const fidelity = new FidelityNotes();
    const { messages } = new OpenAIResponsesFormatter().buildMessages([user(text('hi')), reply(...content), user(RESULT)],
      { participantMode: 'simple', assistantParticipant: 'Claude', fidelity });
    return { turn: (messages as unknown as Array<Record<string, unknown>>).slice(1, -1), altered: [...fidelity.altered] };
  };

  it('is left out and reported, before text, before a call and alone', () => {
    expect(build(ANTHROPIC, text('hello'))).toEqual({
      turn: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'hello' }] }], altered: [1],
    });
    expect(build(ANTHROPIC, CALL)).toEqual({
      turn: [{ type: 'function_call', call_id: 'call_1', name: 'get_time', arguments: '{}' }], altered: [1],
    });
    expect(build(ANTHROPIC)).toEqual({ turn: [], altered: [1] });
  });

  it('OpenAI\'s own is sent as its item, unreported', () => {
    expect(build(OPENAI, CALL)).toEqual({
      turn: [ITEM, { type: 'function_call', call_id: 'call_1', name: 'get_time', arguments: '{}' }], altered: [],
    });
    expect(build(IMPORTED, text('hello')).turn[0]).toEqual(COMPACTION);
  });
});

describe('normalizeResponsesInput, Anthropic\'s reasoning', () => {
  const build = (messages: unknown[]) => {
    const heard: unknown[] = [];
    return { input: normalizeResponsesInput(messages as never, (block) => heard.push(block)), heard };
  };

  it('is left out and reported, before a call and alone', () => {
    const { input, heard } = build([{ role: 'assistant', content: [ANTHROPIC, CALL] }, { role: 'assistant', content: [ANTHROPIC] }]);
    expect(input).toEqual([{ type: 'function_call', call_id: 'call_1', name: 'get_time', arguments: '{}' }]);
    expect(heard).toEqual([ANTHROPIC, ANTHROPIC]);
  });

  it('given as an item of its own is left out and reported, OpenAI\'s sent as its item', () => {
    const { input, heard } = build([ANTHROPIC, OPENAI, RELEASED, { role: 'assistant', content: [OPENAI, RELEASED, IMPORTED] }]);
    expect(input).toEqual([ITEM, REBUILT, ITEM, REBUILT, COMPACTION]);
    expect(heard).toEqual([ANTHROPIC]);
  });
});
