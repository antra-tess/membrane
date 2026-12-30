import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import { normalizeResponsesInput } from '../../src/providers/responses-input.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import { FidelityNotes } from '../../src/utils/fidelity.js';
import { Membrane } from '../../src/membrane.js';

afterEach(() => { vi.unstubAllGlobals(); });

const options = {
  participantMode: 'multiuser' as const,
  assistantParticipant: 'Agent',
  systemPrompt: 'sys',
};
const png = { type: 'base64' as const, mediaType: 'image/png', data: 'iVBORw0KGgo=' };
const call = (id: string) => ({ type: 'tool_use', id, name: 'read_file', input: { path: 'notes.txt' } });
const result = (id: unknown, content: unknown = 'notes: the meeting is at noon.', isError?: unknown) =>
  ({ type: 'tool_result', toolUseId: id, content, ...(isError !== undefined ? { isError } : {}) });
const user = (text: string) => ({ type: 'message', role: 'user', content: [{ type: 'input_text', text }] });
const called = (id: string) => ({ type: 'function_call', call_id: id, name: 'read_file', arguments: '{"path":"notes.txt"}' });
const sent = (id: string) => ({ type: 'function_call_output', call_id: id, output: 'notes: the meeting is at noon.' });

function build(messages: unknown[], more: object = {}) {
  const fidelity = new FidelityNotes();
  const events: unknown[] = [];
  const built = new OpenAIResponsesFormatter().buildMessages(messages as any, { ...options, fidelity, onNormalize: (event: unknown) => events.push(event), ...more } as any);
  return { items: built.messages as any[], altered: [...fidelity.altered], events };
}

describe('Responses: a tool output whose call no input item carries', () => {
  it('is left out of its message\'s items, with nothing of it sent as text, and its message reported', () => {
    const { items, altered } = build([
      { participant: 'User', content: [{ type: 'text', text: 'Before.' }, result('call_9'), { type: 'text', text: 'After.' }] },
    ]);
    expect(items).toEqual([user('Before.'), user('After.')]);
    expect(JSON.stringify(items)).not.toContain('noon');
    expect(altered).toEqual([0]);
  });

  it('reports each one against its own message', () => {
    const { items, altered } = build([
      { participant: 'User', content: [{ type: 'text', text: 'Please read both.' }] },
      { participant: 'User', content: [result('call_8')] },
      { participant: 'Agent', content: [{ type: 'text', text: 'Reading.' }] },
      { participant: 'User', content: [result('call_9')] },
    ]);
    expect(items).toEqual([user('Please read both.'), { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Reading.' }] }]);
    expect(altered).toEqual([1, 3]);
  });

  it('is left out whatever its error flag or content, and from the assistant participant\'s message too', () => {
    for (const block of [
      result('call_9', 'it failed', true),
      result('call_9', 'payload', 1),
      result('call_9', [{ type: 'text', text: 'first-person view' }, { type: 'image', source: png }]),
    ]) {
      for (const participant of ['User', 'Agent']) {
        const { items, altered } = build([{ participant, content: [block] }]);
        expect(items).toEqual([]);
        expect(altered).toEqual([0]);
      }
    }
  });

  it('is sent as before when its call is anywhere in the input, before or after it', () => {
    const { items, altered } = build([
      { participant: 'User', content: [result('call_1')] },
      { participant: 'Agent', content: [call('call_1')] },
      { participant: 'Agent', content: [call('call_2')] },
      { participant: 'User', content: [result('call_2')] },
    ]);
    expect(items).toEqual([sent('call_1'), called('call_1'), called('call_2'), sent('call_2')]);
    expect(altered).toEqual([]);
  });

  it('leaves a paired output as it is beside a call-less one', () => {
    const { items, altered } = build([
      { participant: 'Agent', content: [call('call_1')] },
      { participant: 'User', content: [result('call_1'), result('call_9')] },
    ]);
    expect(items).toEqual([called('call_1'), sent('call_1')]);
    expect(altered).toEqual([1]);
  });

  it('sends every output for a call that is there, native or converted, since which one the call is owed can\'t be told', () => {
    const again = { type: 'function_call_output', call_id: 'call_1', output: 'carried again' };
    const { items, altered, events } = build([
      { participant: 'Agent', content: [call('call_1')] },
      { participant: 'User', content: [result('call_1'), result('call_1', 'a second answer')] },
      { participant: 'User', content: [], metadata: { openaiResponsesItems: [again] } },
      { participant: 'Agent', content: [call('call_1')] },
    ]);
    expect(items).toEqual([called('call_1'), sent('call_1'), { ...sent('call_1'), output: 'a second answer' }, again, called('call_1')]);
    expect(altered).toEqual([]);
    expect(events).toEqual([]);
  });

  it('tells the host through onNormalize, naming the call id', () => {
    const { events } = build([
      { participant: 'Agent', content: [call('call_1')] },
      { participant: 'User', content: [result('call_1'), result('call_9')] },
    ]);
    expect(events).toEqual([{ kind: 'orphan_tool_result_dropped', toolUseId: 'call_9' }]);
  });

  it('pairs with a call carried as a native item, on a block or in a message, of any call type', () => {
    const native = { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'read_file', arguments: '{}' };
    const custom = { type: 'custom_tool_call', id: 'ctc_3', call_id: 'call_3', name: 'shell', input: 'ls' };
    const { items, altered } = build([
      { participant: 'Agent', content: [{ ...call('call_1'), rawItem: native }] },
      { participant: 'Agent', content: [], metadata: { openaiResponsesItems: [{ ...native, id: 'fc_2', call_id: 'call_2' }, custom] } },
      { participant: 'User', content: [result('call_1'), result('call_2'), result('call_3')] },
    ]);
    expect(items.filter((item) => item.type === 'function_call_output').map((item) => item.call_id)).toEqual(['call_1', 'call_2', 'call_3']);
    expect(altered).toEqual([]);
  });

  it('leaves out a native function or custom tool output whose call no item carries, on a block or in a message, and reports its message', () => {
    const onBlock = { type: 'function_call_output', call_id: 'call_9', output: 'carried' };
    const inMessage = { type: 'custom_tool_call_output', call_id: 'call_9', output: 'carried too' };
    const { items, altered } = build([
      { participant: 'Agent', content: [call('call_1')] },
      { participant: 'User', content: [{ ...result('call_9'), rawItem: onBlock }] },
      { participant: 'User', content: [], metadata: { openaiResponsesItems: [inMessage] } },
    ]);
    expect(items).toEqual([called('call_1')]);
    expect(altered).toEqual([1, 2]);
  });

  it('reports each message that carried one call-less native output object', () => {
    const output = { type: 'function_call_output', call_id: 'call_9', output: 'carried' };
    const { items, altered } = build([
      { participant: 'User', content: [{ type: 'text', text: 'Before.' }] },
      { participant: 'User', content: [], metadata: { openaiResponsesItems: [output] } },
      { participant: 'User', content: [], metadata: { openaiResponsesItems: [output] } },
    ]);
    expect(items).toEqual([user('Before.')]);
    expect(altered).toEqual([1, 2]);
  });

  it('passes a native item that isn\'t an object, or whose type isn\'t a string, through as before', () => {
    const odd = [null, { type: 42, call_id: 'call_1' }];
    const { items } = build([
      { participant: 'Agent', content: [], metadata: { openaiResponsesItems: odd } },
      { participant: 'User', content: [result('call_9')] },
    ]);
    expect(items).toEqual([null, { type: 42, call_id: 'call_1' }]);
  });
});

describe('the subscription adapter\'s own conversion of messages in normalized form', () => {
  const wireCall = (id: string) => ({ type: 'tool_use', id, name: 'read_file', input: { path: 'notes.txt' } });
  const wireResult = (id: string, content = 'notes: the meeting is at noon.') => ({ type: 'tool_result', tool_use_id: id, content });

  it('leaves out a tool_result whose call no input item carries, and sends a second for one that is there, telling onDropped the block each came from', () => {
    const orphan = wireResult('call_9', 'zz-orphan');
    const again = wireResult('call_1', 'again');
    const standalone = { type: 'function_call_output', call_id: 'call_7', output: 'zz-standalone' };
    const heard: unknown[] = [];
    const items = normalizeResponsesInput([
      { role: 'user', content: [{ type: 'text', text: 'Read it.' }] },
      { role: 'assistant', content: [wireCall('call_1')] },
      { role: 'user', content: [wireResult('call_1'), again, orphan] },
      standalone,
    ] as any, (block) => heard.push(block));
    expect(items.map((item: any) => item.type)).toEqual(['message', 'function_call', 'function_call_output', 'function_call_output']);
    expect(items.slice(2).map((item: any) => item.call_id)).toEqual(['call_1', 'call_1']);
    expect(JSON.stringify(items)).not.toContain('zz-');
    expect(heard).toHaveLength(2);
    expect(heard[0]).toBe(orphan);
    expect(heard[1]).toBe(standalone);
  });

  it('tells onDropped once of a call-less output whose conversion also changed it, in a message or on its own', () => {
    const failed = { ...wireResult('call_7'), is_error: true };
    const lossy = { ...wireResult('call_8'), content: [{ type: 'document' }] };
    const alone = { ...wireResult('call_9'), is_error: true };
    const notAnImage = () => ({ type: 'input_image', image_url: 'data:image/png;base64,bm90IGFuIGltYWdl' });
    const native = { type: 'function_call_output', call_id: 'call_6', output: [notAnImage(), notAnImage()] };
    const paired = { ...wireResult('call_1'), is_error: true };
    const pairedPart = notAnImage();
    const heard: unknown[] = [];
    const items = normalizeResponsesInput([
      { role: 'assistant', content: [wireCall('call_1')] },
      { role: 'user', content: [paired, failed, lossy] },
      alone,
      native,
      { type: 'function_call_output', call_id: 'call_1', output: [pairedPart] },
    ] as any, (block) => heard.push(block));
    expect(items.map((item: any) => item.type)).toEqual(['function_call', 'function_call_output', 'function_call_output']);
    expect(heard).toHaveLength(6);
    [paired, failed, lossy, alone, native, pairedPart].forEach((block, index) => expect(heard[index]).toBe(block));
  });

  it('keeps an output whose call is anywhere in the input, and sends nothing else differently', () => {
    const heard: unknown[] = [];
    const items = normalizeResponsesInput([
      { role: 'user', content: [wireResult('call_1')] },
      { role: 'assistant', content: [wireCall('call_1')] },
    ] as any, (block) => heard.push(block));
    expect(items.map((item: any) => item.type)).toEqual(['function_call_output', 'function_call']);
    expect(heard).toEqual([]);
  });

  it('sends the request without it, and onContentAltered hears the block the host handed in', async () => {
    const bodies: any[] = [];
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return new Response('', { status: 500 });
    }));
    const orphan = wireResult('call_9', 'zz-orphan');
    const heard: unknown[] = [];
    await new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: async () => ({ token: 'zz-token' }) }).complete({
      model: 'gpt-5.4', maxTokens: 32,
      messages: [{ role: 'user', content: [{ type: 'text', text: 'Read it.' }, orphan] }],
    } as any, { onContentAltered: (block) => heard.push(block) }).catch(() => undefined);
    expect(bodies.length).toBeGreaterThan(0);
    expect(JSON.stringify(bodies[0].input)).not.toContain('zz-orphan');
    expect(bodies[0].input.some((item: any) => item.type === 'function_call_output')).toBe(false);
    expect(heard).toContain(orphan);
  });
});

describe('Responses: what the check can\'t judge is sent as given', () => {
  const shellCall = (n: string) => ({ type: 'local_shell_call', id: `lsc_${n}`, call_id: 'same', action: { type: 'exec', command: ['ls'], env: {} }, status: 'completed' });
  const shellOutput = (n: string) => ({ type: 'local_shell_call_output', id: `lsc_${n}`, output: n });
  const output = (id: unknown) => ({ type: 'function_call_output', call_id: id, output: 'carried' });
  const cases: Record<string, unknown[]> = {
    'a server-side tool search, whose call_id is null on both items': [
      { type: 'tool_search_call', call_id: null, execution: 'server', arguments: {}, status: 'completed' },
      { type: 'tool_search_output', call_id: null, execution: 'server', status: 'completed', tools: [{ type: 'function', name: 'read_file' }] },
    ],
    'local shell outputs that name their calls by id, where the calls share a call_id': [shellCall('A'), shellCall('B'), shellOutput('A'), shellOutput('A'), shellOutput('B')],
    'a local shell output ahead of its call': [shellCall('A'), shellOutput('A'), shellOutput('B'), shellCall('B')],
    'an output of another type, with no call': [
      { type: 'computer_call_output', call_id: 'call_9', output: {} },
      { type: 'shell_call_output', call_id: 'call_9', output: [] },
      { type: 'program_output', id: 'po_1', call_id: 'call_9', result: '', status: 'completed' },
      shellOutput('A'),
    ],
    'a function output with no call_id, which the API\'s types allow': [output(null), output(undefined)],
    'a function output whose id a call of another type carries': [{ type: 'local_shell_call', id: 'lsc_1', call_id: 'call_1' }, output('call_1')],
    'an output beside an item_reference, which may stand for its call': [{ type: 'item_reference', id: 'fc_1' }, output('call_1')],
    'an output beside an item_reference without its optional type': [{ id: 'fc_1' }, output('call_1')],
  };
  for (const [name, given] of Object.entries(cases)) {
    it(name, () => {
      const { items, altered, events } = build([{ participant: 'Agent', content: [], metadata: { openaiResponsesItems: given } }]);
      expect(items).toEqual(given);
      expect(altered).toEqual([]);
      expect(events).toEqual([]);
      const heard: unknown[] = [];
      expect(normalizeResponsesInput(given as any, (block) => heard.push(block))).toEqual(given);
      expect(heard).toEqual([]);
    });
  }

  const compaction = { type: 'compaction', encrypted_content: 'opaque' };
  const customOutput = (id: string) => ({ type: 'custom_tool_call_output', call_id: id, output: 'carried' });
  // An output after a compaction item is sent; one before the first is judged by the calls anywhere in the input.
  const compacted: Record<string, { given: unknown[]; dropped: number[] }> = {
    'after it': { given: [compaction, output('call_8'), customOutput('call_9')], dropped: [] },
    'before it': { given: [output('call_8'), customOutput('call_9'), compaction], dropped: [0, 1] },
    'on both sides, with one call_id': { given: [output('call_9'), compaction, output('call_9')], dropped: [0] },
    'before it, with the call after it': { given: [output('call_1'), compaction, called('call_1')], dropped: [] },
    'between two': { given: [output('call_7'), compaction, output('call_8'), compaction, output('call_9')], dropped: [0] },
    'after a compaction_summary item': { given: [{ ...compaction, type: 'compaction_summary' }, output('call_8'), customOutput('call_9')], dropped: [] },
    'before a compaction_summary item': { given: [output('call_9'), { ...compaction, type: 'compaction_summary' }], dropped: [0] },
    'after a context_compaction item': { given: [{ ...compaction, type: 'context_compaction' }, output('call_8'), customOutput('call_9')], dropped: [] },
    'before a context_compaction item': { given: [output('call_9'), { ...compaction, type: 'context_compaction' }], dropped: [0] },
    'before a compaction_trigger, which holds no history': { given: [output('call_9'), { type: 'compaction_trigger' }], dropped: [0] },
    'after a compaction_trigger, which holds no history': { given: [{ type: 'compaction_trigger' }, output('call_9')], dropped: [1] },
  };
  for (const [name, { given, dropped }] of Object.entries(compacted)) {
    it(`compaction item, call-less output ${name}: leaves out ${dropped.length}`, () => {
      const kept = given.filter((_, index) => !dropped.includes(index));
      const { items, altered, events } = build(given.map((item) => ({ participant: 'Agent', content: [], metadata: { openaiResponsesItems: [item] } })));
      expect(items).toEqual(kept);
      expect(altered).toEqual(dropped);
      expect(events).toEqual(dropped.map((index) => ({ kind: 'orphan_tool_result_dropped', toolUseId: (given[index] as any).call_id })));
      const heard: unknown[] = [];
      expect(normalizeResponsesInput(given as any, (block) => heard.push(block))).toEqual(kept);
      expect(heard).toEqual(dropped.map((index) => given[index]));
    });
  }

  it('judges a converted tool_result by the compaction item too', () => {
    const { items, altered } = build([
      { participant: 'User', content: [result('call_8')] },
      { participant: 'Agent', content: [{ type: 'text', text: '', rawItem: compaction }] },
      { participant: 'User', content: [result('call_9')] },
    ]);
    expect(items).toEqual([compaction, sent('call_9')]);
    expect(altered).toEqual([0]);
  });

  it('the subscription adapter sends the output after a compaction item, and leaves out the one before it', async () => {
    const bodies: any[] = [];
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return new Response('{}', { status: 400 });
    }));
    const before = { type: 'tool_result', tool_use_id: 'call_8', content: 'zz-before' };
    const heard: unknown[] = [];
    await new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: async () => ({ token: 'zz-token' }) }).complete({
      model: 'gpt-5.4', maxTokens: 32,
      messages: [
        { role: 'user', content: [before] },
        compaction,
        { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call_9', content: '42' }] },
      ],
    } as any, { onContentAltered: (block) => heard.push(block) }).catch(() => undefined);
    expect(bodies).toHaveLength(1);
    expect(bodies[0].input).toEqual([compaction, { type: 'function_call_output', call_id: 'call_9', output: '42' }]);
    expect(heard).toEqual([before]);
  });

  it('doesn\'t take an item that isn\'t a call, but carries a call_id, for the call', () => {
    const message = { ...user('Look.'), call_id: 'call_9' };
    const reasoning = { type: 'reasoning', id: 'rs_1', summary: [], call_id: 'call_9' };
    const given = [message, reasoning, output('call_9')];
    expect(build([{ participant: 'User', content: [], metadata: { openaiResponsesItems: given } }]).items).toEqual([message, reasoning]);
    expect(normalizeResponsesInput(given as any)).toEqual([message, reasoning]);
  });
});

describe('Responses: a request that continues an earlier response', () => {
  async function sentInput(mode: 'api' | 'subscription', providerParams: Record<string, unknown>) {
    const bodies: any[] = [];
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return new Response('{}', { status: 400 });
    }));
    const adapter = new OpenAIResponsesAPIAdapter({ mode, credentials: async () => ({ token: 'zz-token' }) });
    await new Membrane(adapter, { formatter: new OpenAIResponsesFormatter() }).complete({
      messages: [{ participant: 'User', content: [result('call_1')] }],
      config: { model: 'gpt-5.4', maxTokens: 32 },
      providerParams,
    } as any).catch(() => undefined);
    expect(bodies).toHaveLength(1);
    return bodies[0];
  }

  for (const mode of ['api', 'subscription'] as const) {
    for (const params of [{ previous_response_id: 'resp_1' }, { conversation: { id: 'conv_1' } }]) {
      it(`${mode} mode sends an output whose call may lie there, with ${Object.keys(params)[0]}`, async () => {
        expect(await sentInput(mode, params)).toMatchObject({ ...params, input: [sent('call_1')] });
      });
    }

    it(`${mode} mode leaves it out where the param is null`, async () => {
      expect((await sentInput(mode, { previous_response_id: null })).input).toEqual([]);
    });
  }
});
