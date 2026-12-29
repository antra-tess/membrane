import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpenAIResponsesFormatter, OPENAI_RESPONSES_ITEMS_METADATA_KEY } from '../../src/formatters/openai-responses.js';
import { Membrane } from '../../src/membrane.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';

afterEach(() => vi.unstubAllGlobals());

const BP = { mode: 'explicit' };
const text = (value: string) => ({ type: 'text' as const, text: value });
const user = (value: string, cacheBreakpoint = false) => ({ participant: 'user', content: [text(value)], cacheBreakpoint });
const agent = (value: string, cacheBreakpoint = false) => ({ participant: 'Codex', content: [text(value)], cacheBreakpoint });
const result = (value: unknown, cacheBreakpoint = false, id = 'c1') => ({ participant: 'user', content: [{ type: 'tool_result', toolUseId: id, content: value }], cacheBreakpoint });
const call = (id: string) => ({ type: 'function_call', call_id: id, name: 'read', arguments: '{}' });
const native = (items: unknown[], cacheBreakpoint = false) => ({ participant: 'user', content: [], metadata: { [OPENAI_RESPONSES_ITEMS_METADATA_KEY]: items }, cacheBreakpoint });

function freeze<T>(value: T): T {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) { Object.freeze(value); Object.values(value).forEach(freeze); }
  return value;
}

/** Send frozen messages through membrane; what went out, and what the caller was told. */
async function send(messages: unknown[], { model = 'gpt-5.6-sol', subscription = false, promptCaching = true } = {}) {
  let body: any;
  const reply = { status: 'completed', output: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init: { body: string }) => {
    body = JSON.parse(init.body);
    return subscription
      ? new Response(`data: ${JSON.stringify({ type: 'response.completed', response: reply })}\n\n`)
      : new Response(JSON.stringify(reply));
  }));
  const receipts: any[] = [];
  const adapter = new OpenAIResponsesAPIAdapter(subscription
    ? { mode: 'subscription', sessionId: 's', credentials: async () => ({ token: 't' }) } : { apiKey: 'x' });
  const response = await new Membrane(adapter, { formatter: new OpenAIResponsesFormatter(), assistantParticipant: 'Codex' }).complete({
    messages: freeze(messages) as any, config: { model, maxTokens: 10 }, cacheMarkers: 'cm-owned', promptCaching,
    onCacheWireReceipt: (receipt) => receipts.push(receipt),
  });
  return { body, input: body.input as any[], markers: receipts[0].markers as any[], counted: response.details.cache.markersInRequest };
}
const marked = (input: any[]) => input.flatMap((item, i) => {
  const parts = item.content ?? item.output;
  return Array.isArray(parts) && parts.some((part: any) => part.prompt_cache_breakpoint) ? [i] : [];
});

describe('OpenAI cache breakpoints', () => {
  it('marks the messages the caller marked, and says so in the receipt', async () => {
    const { input, markers, counted } = await send([user('a', true), user('b'), user('c', true)]);
    expect(input[0]).toEqual({ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'a', prompt_cache_breakpoint: BP }] });
    expect(marked(input)).toEqual([0, 2]);
    expect(markers).toHaveLength(2);
    expect(counted).toBe(2);
  });

  it('moves a marker off an assistant message to the item before it; the receipt keeps one marker per caller mark', async () => {
    const { input, markers } = await send([user('question'), agent('answer', true), agent('more', true), user('next', true)]);
    expect(marked(input)).toEqual([0, 3]);
    expect(markers).toHaveLength(3);
  });

  it('marks a string tool output or string content as a one-part array', async () => {
    const { input } = await send([native([{ role: 'developer', content: 'rules' }], true), native([call('c1')]), result('seen', true)]);
    expect(input[0]).toEqual({ role: 'developer', content: [{ type: 'input_text', text: 'rules', prompt_cache_breakpoint: BP }] });
    expect(input[2].output).toEqual([{ type: 'input_text', text: 'seen', prompt_cache_breakpoint: BP }]);
  });

  it('keeps a native breakpoint already there, with its lifetime', async () => {
    const own = { mode: 'explicit', ttl: '12h' };
    const { input } = await send([native([{ role: 'user', content: [{ type: 'input_text', text: 'a', prompt_cache_breakpoint: own }] }]), agent('b', true)]);
    expect(input[0].content[0].prompt_cache_breakpoint).toEqual(own);
  });

  it('keeps the breakpoint on an image that goes as a placeholder', async () => {
    const { input } = await send([native([{ role: 'user', content: [{ type: 'input_image', image_url: 'data:image/svg+xml;base64,PHN2Zy8+' }] }], true)]);
    expect(input[0].content[0]).toMatchObject({ type: 'input_text', prompt_cache_breakpoint: BP });
  });

  it.each([['gpt-5.4', false], ['gpt-5', false], ['o3', false], ['gpt-5.6-sol', true]] as const)(
    'sends %s (subscription: %s) the body it gets without marks', async (model, subscription) => {
      const history = (mark: boolean) => [user('a', mark), agent('b', mark), native([call('c1')]), result('r', mark)];
      const { body } = await send(history(true), { model, subscription });
      expect(body).toEqual((await send(history(false), { model, subscription })).body);
      expect(body.input[3].output).toBe('r');
    });

  it.each(['gpt-5.6-sol', 'gpt-6', 'gpt-6.3-astra'])('sends them to %s', async (model) => {
    expect(marked((await send([user('a', true)], { model })).input)).toEqual([0]);
  });

  it('sends and reports none with caching off', async () => {
    const { input, markers } = await send([user('a', true)], { promptCaching: false });
    expect(marked(input)).toEqual([]);
    expect(markers).toEqual([]);
  });

  it('marks the item before a message that sends nothing', async () => {
    const { input, markers } = await send([user('a'), { ...agent('', true), content: [{ type: 'thinking', thinking: 'x' }] }, user('b', true)]);
    expect(marked(input)).toEqual([0, 1]);
    expect(markers).toHaveLength(2);
  });

  it('keeps one receipt marker per mark when that item is marked already', async () => {
    const nothing = { ...agent('', true), content: [{ type: 'thinking', thinking: 'x' }] };
    const { markers } = await send([user('0'), user('a', true), nothing, user('b', true), agent('c'), user('d', true)]);
    expect(markers).toHaveLength(4);
  });

  it('marks the last part with content when an empty one follows it', async () => {
    const parts = [{ type: 'input_text', text: 'long' }, { type: 'input_text', text: '' }];
    const { input } = await send([native([{ role: 'user', content: parts }], true), native([call('c'), { type: 'function_call_output', call_id: 'c', output: parts }], true)]);
    for (const got of [input[0].content, input[2].output]) expect(got).toEqual([{ ...parts[0], prompt_cache_breakpoint: BP }, parts[1]]);
  });

  it.each([['', 'a string'], [[{ type: 'input_text', text: '' }], 'a part']])('never marks an empty tool output (%j, %s)', async (output) => {
    const { input } = await send([user('a'), native([call('c'), { type: 'function_call_output', call_id: 'c', output }], true)]);
    expect(marked(input)).toEqual([0]);
    expect(input[2].output).toEqual(output);
  });

  it.each([
    ['the call a tool output answers', { type: 'function_call_output', call_id: 'a', output: [{ type: 'input_text', text: 'r' }] }, { call_id: 'b' }],
    ['a reasoning item', { type: 'reasoning', summary: [], content: [], encrypted_content: 'a' }, { encrypted_content: 'b' }],
  ])('hashes %s', async (_name, item, change) => {
    const hash = async (first: object) => (await send([native([call('a'), call('b'), first]), user('end', true)])).markers[0].prefixHash;
    expect(await hash(item)).toBe(await hash(item));
    expect(await hash({ ...item, ...change })).not.toBe(await hash(item));
  });
});

describe('a cache breakpoint on a tool output left out because its call isn\'t in the input', () => {
  const orphan = { type: 'function_call_output', call_id: 'gone', output: 'zz-gone' };

  it.each([
    ['converted', result('zz-gone', true, 'gone')],
    ['native', native([orphan], true)],
  ])('marks the item before it, and the receipt describes what was sent (%s)', async (_name, leftOut) => {
    const got = await send([user('a'), user('b'), leftOut, user('c')]);
    expect(got.input.map((item) => item.content[0].text)).toEqual(['a', 'b', 'c']);
    expect(marked(got.input)).toEqual([1]);
    expect(got.counted).toBe(1);
    expect(got.markers).toEqual((await send([user('a'), user('b', true), user('c')])).markers);
  });

  it('keeps one receipt marker per mark when the item before is marked already', async () => {
    const got = await send([user('0'), user('a', true), result('zz-gone', true, 'gone'), user('b', true)]);
    expect(marked(got.input)).toEqual([0, 1, 2]);
    expect(got.markers).toHaveLength(3);
  });

  it('passes over it for a mark on a later message that sends nothing', async () => {
    const nothing = { ...agent('', true), content: [{ type: 'thinking', thinking: 'x' }] };
    const got = await send([user('a'), result('zz-gone', false, 'gone'), nothing, user('b')]);
    expect(marked(got.input)).toEqual([0]);
    expect(got.markers).toHaveLength(1);
  });

  it('marks what else its message sends', async () => {
    const got = await send([user('a'), { ...user('b', true), content: [text('b'), ...result('zz-gone', false, 'gone').content] }, user('c')]);
    expect(marked(got.input)).toEqual([1]);
    expect(got.markers).toHaveLength(1);
  });

  it('marks and reports none when nothing is sent before it', async () => {
    const got = await send([result('zz-gone', true, 'gone'), user('a')]);
    expect(marked(got.input)).toEqual([]);
    expect(got.markers).toEqual([]);
  });

  it('stays on an output that is sent since it follows a compaction item', async () => {
    const got = await send([native([{ type: 'compaction', encrypted_content: 'x' }]), result('kept', true, 'gone')]);
    expect(marked(got.input)).toEqual([1]);
    expect(got.markers).toHaveLength(1);
  });

  it('subscription mode tells the host of the marked item it handed in, not a copy', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('{}', { status: 400 })));
    const item = { ...orphan, cache_control: { type: 'ephemeral' } };
    const heard: unknown[] = [];
    await new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: async () => ({ token: 't' }) }).complete(
      { model: 'gpt-5.6-sol', maxTokens: 10, messages: [item] } as any, { onContentAltered: (block) => heard.push(block) },
    ).catch(() => undefined);
    expect(heard).toHaveLength(1);
    expect(heard[0]).toBe(item);
  });
});
