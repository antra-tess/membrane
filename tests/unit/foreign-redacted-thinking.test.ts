import { afterEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { AnthropicAdapter, toAnthropicContent } from '../../src/providers/anthropic.js';
import { BedrockAdapter } from '../../src/providers/bedrock.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import { stubFetchWithSseLines } from '../helpers/sse-fixtures.js';
import type { ContentBlock, NormalizedMessage, ProviderAdapter, RedactedThinkingContent, RoundReport } from '../../src/types/index.js';
import type { PrefillFormatter } from '../../src/formatters/types.js';

/**
 * Anthropic refuses a request holding a `redacted_thinking` block OpenAI made
 * (#193): "Invalid `data` in `redacted_thinking` block".
 */

afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const ITEM = { type: 'reasoning', id: 'rs_1', summary: [], encrypted_content: 'openai-cipher' };
const redacted = (fields: Partial<RedactedThinkingContent> = {}): RedactedThinkingContent =>
  ({ type: 'redacted_thinking', data: 'openai-cipher', ...fields });
const OPENAI = redacted({ itemId: 'rs_1', outputIndex: 0, rawItem: ITEM });
const ANTHROPIC: RedactedThinkingContent = { type: 'redacted_thinking', data: 'anthropic-cipher' };
const text = (t: string): ContentBlock => ({ type: 'text', text: t });
const CALL: ContentBlock = { type: 'tool_use', id: 'call_1', name: 'get_time', input: {} };
const user = (...content: ContentBlock[]): NormalizedMessage => ({ participant: 'User', content });
const reply = (...content: ContentBlock[]): NormalizedMessage => ({ participant: 'Claude', content });

/** Each sign alone, and what an application's edit leaves. */
const MARKED: Array<[string, RedactedThinkingContent]> = [
  ['as the adapter made it', OPENAI],
  ['with its `rawItem` removed, as context-manager does', redacted({ itemId: 'rs_1', outputIndex: 0 })],
  ['only `rawItem`', redacted({ rawItem: ITEM })],
  ['only `rawItem`, a compaction, as connectome-host imports one', redacted({ rawItem: { type: 'compaction', id: 'cmp_1', encrypted_content: 'openai-cipher' } })],
  ['only `itemId`', redacted({ itemId: 'rs_1' })],
  ['only `outputIndex`, 0', redacted({ outputIndex: 0 })],
];

const anthropic = () => new AnthropicAdapter({ apiKey: 'test', cacheKeepalive: { enabled: false } });
const bedrock = () => new BedrockAdapter({ accessKeyId: 'test', secretAccessKey: 'test', region: 'us-west-2' });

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
const openaiReply = (item: object) => [{ type: 'response.completed', response: {
  id: 'resp_1', model: 'gpt-5.4', status: 'completed', usage: { input_tokens: 1, output_tokens: 2 },
  output: [item, { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'from GPT' }] }],
} }];

async function run(adapter: ProviderAdapter, formatter: PrefillFormatter, model: string, messages: NormalizedMessage[]) {
  const stream = new Membrane(adapter, { formatter }).streamYielding({ messages, config: { model, maxTokens: 64 }, toolMode: 'native' });
  let round: RoundReport | undefined;
  let content: ContentBlock[] = [];
  for await (const event of stream) {
    if (event.type === 'usage' && event.round) round ??= event.round;
    if (event.type === 'complete') content = event.response.content;
    if (event.type === 'error') throw event.error;
  }
  return { round, content };
}

function askOpenAI(messages: NormalizedMessage[], item: object = ITEM) {
  stubFetchWithSseLines(openaiReply(item).map((event) => JSON.stringify(event)));
  return run(new OpenAIResponsesAPIAdapter({ apiKey: 'test' }), new OpenAIResponsesFormatter(), 'gpt-5.4', messages);
}

async function askClaude(messages: NormalizedMessage[]) {
  const adapter = anthropic();
  const sent = vi.fn(async (_body: any) => ({
    controller: { abort() {} },
    async *[Symbol.asyncIterator]() { yield* structuredClone(ANTHROPIC_REPLY); },
  }));
  const client: Record<string, unknown> = { messages: { stream: sent } };
  client.withOptions = () => client;
  (adapter as unknown as { client: unknown }).client = client;
  const result = await run(adapter, new NativeFormatter(), 'claude-haiku-4-5', messages);
  return { ...result, body: sent.mock.calls[0]![0] };
}

describe('a stored conversation that moves from OpenAI to Anthropic', () => {
  const { id: _id, ...ITEM_WITHOUT_ID } = ITEM;
  const release = ({ rawItem: _rawItem, ...block }: any) => block;

  it.each([
    ['as it came', ITEM, (block: ContentBlock) => block],
    ['with `rawItem` removed by an edit', ITEM, release],
    ['whose item had no id, with `rawItem` removed by an edit', ITEM_WITHOUT_ID, release],
  ])('leaves OpenAI\'s reasoning out and names its message (%s)', async (_name, item, edit) => {
    const first = await askOpenAI([user(text('hi'))], item);
    expect(first.content.map((block) => block.type)).toEqual(['redacted_thinking', 'text']);

    const stored: ContentBlock[] = JSON.parse(JSON.stringify(first.content.map(edit)));
    const { body, round } = await askClaude([user(text('hi')), reply(...stored), user(text('again'))]);
    expect(body.messages.map((m: any) => [m.role, m.content.map((b: any) => b.type)]))
      .toEqual([['user', ['text']], ['assistant', ['text']], ['user', ['text']]]);
    expect(round).toMatchObject({ altered: { messages: [1], injected: [] }, fidelity: 'established' });
  });

  it('still sends Anthropic its own reasoning, unreported', async () => {
    const { content } = await askClaude([user(text('hi'))]);
    expect(content).toEqual([ANTHROPIC, text('from Claude')]);

    const { body, round } = await askClaude([user(text('u0')), reply(OPENAI, text('a1')), user(text('u2')), reply(...content), user(text('u4'))]);
    expect(body.messages[1].content).toEqual([text('a1')]);
    expect(body.messages[3].content).toEqual([ANTHROPIC, text('from Claude')]);
    expect(round!.altered.messages).toEqual([1]);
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

  it.each(MARKED)('is left out and reported, Anthropic\'s own kept (%s)', (_shape, theirs) => {
    const heard: unknown[] = [];
    const built = build(history(theirs, ANTHROPIC, text('hello')), (block) => heard.push(block));
    expect(built.messages[1].content).toEqual([ANTHROPIC, text('hello')]);
    expect(heard).toHaveLength(1);
    expect(heard[0]).toBe(theirs);
  });

  it.each([
    ['a `rawItem` with no type', { rawItem: { id: 'x' } }],
    ['a `rawItem` of another type', { rawItem: { type: 'redacted_thinking' } }],
    ['`itemId` and `outputIndex` null', { itemId: null, outputIndex: null }],
  ])('is still sent as `data` where nothing shows OpenAI made it (%s)', (_shape, fields) => {
    const heard: unknown[] = [];
    const built = build(history({ ...ANTHROPIC, ...fields }, text('hello')), (block) => heard.push(block));
    expect(built.messages[1].content).toEqual([ANTHROPIC, text('hello')]);
    expect(heard).toEqual([]);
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

it.each(MARKED)('toAnthropicContent leaves OpenAI\'s reasoning out and keeps Anthropic\'s (%s)', (_shape, theirs) => {
  expect(toAnthropicContent([theirs, ANTHROPIC, text('hello')])).toEqual([ANTHROPIC, text('hello')]);
});

it('a system change isn\'t placed before a turn that held only OpenAI\'s reasoning', async () => {
  const change: NormalizedMessage = { participant: 'System', content: [{ type: 'system_change', addSystem: ['s'] } as ContentBlock] };
  const { body } = await askClaude([user(text('u0')), change, reply(OPENAI), user(text('u2')), reply(text('a3')), user(text('u4'))]);
  expect(body.messages.map((m: { role: string }) => m.role)).toEqual(['user', 'user', 'system', 'assistant', 'user']);
});
