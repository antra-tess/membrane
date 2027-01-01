import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import type { MembraneConfig, NormalizedMessage, NormalizedRequest, RoundReport } from '../../src/types/index.js';

/** The API's answer to a file it can't read, as the subscription endpoint sent it. */
const INVALID_FILE = {
  type: 'invalid_request_error', param: 'input', code: 'invalid_file',
  message: 'The file you uploaded is badly formatted or corrupted. Please fix the file and try again.',
};

const pdf = (name: string) => Buffer.from(`%PDF-1.4\n${name}`).toString('base64');
const text = (value: string) => ({ type: 'text', text: value });
const document = (name: string) => ({ type: 'document', filename: `${name}.pdf`, source: { type: 'base64', data: pdf(name), mediaType: 'application/pdf' } });
const from = (participant: string, ...content: unknown[]) => ({ participant, content }) as NormalizedMessage;
const user = (...names: string[]) => from('User', text('read'), ...names.map(document));

type Part = { type: string; filename?: string; file_data?: string; text?: string };
type Body = { input: Array<{ content?: Part[]; output?: Part[] | string }>; stream?: boolean };

/** The PDFs in a request: a file by its name, a note by its name in brackets. */
const pdfsIn = ({ input }: Body) => input.flatMap(({ content, output }) => [content, output].flatMap((parts) => (Array.isArray(parts) ? parts : [])).flatMap((part) =>
  part.type === 'input_file' ? [part.filename!.replace('.pdf', '')]
    : part.text?.startsWith('[Document') ? [`(${/Document (\w+)\.pdf/.exec(part.text)![1]})`] : []));

const sse = (...events: object[]) =>
  new Response(events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } });
const completed = (output: object[] = [{ type: 'message', id: 'm', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }]) =>
  ({ id: 'r', model: 'gpt-5.4', status: 'completed', output, usage: { input_tokens: 5, output_tokens: 1, total_tokens: 6 } });
const answer = (body: Body, output?: object[]) =>
  !body.stream ? Response.json(completed(output))
    : sse(...(output ? [] : [{ type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: 'ok' }]),
      { type: 'response.completed', response: completed(output) });
const refusal = (body: object = { error: INVALID_FILE }, status = 400) => Response.json(body, { status });

/** An API that can't read the files whose name starts with "bad". `sent` is each request's PDFs. */
function serve(respond: (body: Body, call: number) => Response | Promise<Response> | undefined = () => undefined) {
  const sent: string[][] = [];
  vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init: RequestInit) => {
    init.signal?.throwIfAborted();
    const body = JSON.parse(String(init.body)) as Body;
    sent.push(pdfsIn(body));
    return await respond(body, sent.length)
      ?? (sent.at(-1)!.some((name) => name.startsWith('bad')) ? refusal() : answer(body));
  }));
  return sent;
}

const api = () => new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' });
const subscription = () => new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: async () => ({ token: 'test' }) });
const membraneOn = (adapter = api(), config: MembraneConfig = {}) =>
  new Membrane(adapter, { formatter: new OpenAIResponsesFormatter(), assistantParticipant: 'Agent', retry: { retryDelayMs: 1 }, ...config });
const request = (messages: NormalizedMessage[], extra: Partial<NormalizedRequest> = {}): NormalizedRequest =>
  ({ messages, config: { model: 'gpt-5.4', maxTokens: 64 }, ...extra });

async function yielded(membrane: Membrane, asked: NormalizedRequest, options: Parameters<Membrane['streamYielding']>[1] = {}) {
  const rounds: RoundReport[] = [];
  let tokens = '';
  for await (const event of membrane.streamYielding(asked, options)) {
    if (event.type === 'usage' && event.round) rounds.push(event.round);
    if (event.type === 'tokens') tokens += event.content;
    if (event.type === 'error') throw event.error;
    if (event.type === 'complete') return { response: event.response, rounds, tokens };
  }
  throw new Error('the stream ended without a response');
}

const entryPoints: Array<[string, (membrane: Membrane, messages: NormalizedMessage[]) => Promise<any>]> = [
  ['complete()', (membrane, messages) => membrane.complete(request(messages))],
  ['stream()', (membrane, messages) => membrane.stream(request(messages))],
  ['stream() in XML tool mode', (membrane, messages) => membrane.stream(request(messages, { toolMode: 'xml' }))],
  ['streamYielding()', async (membrane, messages) => (await yielded(membrane, request(messages))).response],
  ['streamYielding() in XML tool mode', async (membrane, messages) => (await yielded(membrane, request(messages, { toolMode: 'xml' }))).response],
];

let warned: ReturnType<typeof vi.spyOn>;
beforeEach(() => { warned = vi.spyOn(console, 'warn').mockImplementation(() => {}); });
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('a PDF the API refuses', () => {
  describe.each(entryPoints)('%s', (_name, run) => {
    it.each([['API', api], ['subscription', subscription]])('in %s mode: the request goes again with a note, and later turns send the note at once', async (_mode, adapter) => {
      const sent = serve();
      const membrane = membraneOn(adapter());
      const response = await run(membrane, [user('bad')]);
      expect(sent).toEqual([['bad'], ['(bad)']]);
      expect(response.content).toMatchObject([{ type: 'text', text: 'ok' }]);
      expect(response.usage).toMatchObject({ inputTokens: 5, outputTokens: 1 });
      expect(response.details.usage.discardedAttempts).toBeUndefined();
      expect(response.details.timing).toMatchObject({ attempts: 2 });
      expect(response.details.timing.retryDelaysMs).toBeUndefined();
      expect(warned).toHaveBeenCalledTimes(1);

      await run(membrane, [user('bad'), from('Agent', text('ok')), from('User', text('next'))]);
      expect(sent.slice(2)).toEqual([['(bad)']]);
    });

    it('a second refusal ends the call with its error, after one retry', async () => {
      const sent = serve(() => refusal());
      await expect(run(membraneOn(), [user('a')])).rejects.toMatchObject({ providerErrorCode: 'invalid_file', httpStatus: 400 });
      expect(sent).toEqual([['a'], ['(a)']]);
    });

    it('a server error before or on the retry is retried as any other', async () => {
      const sent = serve((_body, call) => (call % 2 === 1 ? refusal({ error: { message: 'busy' } }, 500) : undefined));
      const response = await run(membraneOn(), [user('bad')]);
      expect(sent).toEqual([['bad'], ['bad'], ['(bad)'], ['(bad)']]);
      expect(response.details.timing).toMatchObject({ attempts: 4, retryDelaysMs: [1, 1] });
    });
  });

  it('the error body is also read with its fields at the top', async () => {
    const sent = serve((_body, call) => (call === 1 ? refusal(INVALID_FILE) : undefined));
    await membraneOn().complete(request([user('a')]));
    expect(sent).toEqual([['a'], ['(a)']]);
  });

  it('the retry needs neither `retry` nor the onError hook, which is for scheduled retries', async () => {
    const onError = vi.fn(() => 'abort' as const);
    const membrane = membraneOn(api(), { hooks: { onError } });
    const sent = serve();
    await membrane.complete(request([user('bad1')]), { retry: false });
    await membrane.stream(request([user('bad2')]), { retry: false });
    expect(sent).toEqual([['bad1'], ['(bad1)'], ['bad2'], ['(bad2)']]);
    expect(onError).not.toHaveBeenCalled();
  });

  it('the beforeRequest hook sees the request that goes again', async () => {
    const seen: string[][] = [];
    const beforeRequest = vi.fn((_normalized: unknown, built: any) => { seen.push(pdfsIn({ input: built.messages })); return built; });
    const sent = serve();
    await yielded(membraneOn(api(), { hooks: { beforeRequest } }), request([user('bad')]));
    expect(seen).toEqual([['bad'], ['(bad)']]);
    expect(sent).toEqual(seen);
  });

  it.each(['native', 'xml'] as const)('the round report counts the noted messages as altered, in %s tool mode', async (toolMode) => {
    const sent = serve();
    const membrane = membraneOn();
    const first = await yielded(membrane, request([from('User', text('hi')), user('good'), user('bad')], { toolMode }));
    expect(first.rounds).toMatchObject([{ index: 0, fidelity: 'established', altered: { messages: [1, 2] }, usage: { inputTokens: 5, outputTokens: 1 } }]);
    expect(sent).toEqual([['good', 'bad'], ['(good)', '(bad)']]);
  });

  it('a file refused in a later round of a tool loop is noted there, and the rounds and calls are counted', async () => {
    const call = { type: 'function_call', id: 'fc', call_id: 'c', name: 'look', arguments: '{}' };
    const sent = serve((body, n) => (n === 1 ? answer(body, [call]) : undefined));
    const stream = membraneOn().streamYielding(request([user('good')], { tools: [{ name: 'look', description: '', inputSchema: { type: 'object' } }] as any }));
    const rounds: RoundReport[] = [];
    let response: any;
    for await (const event of stream) {
      if (event.type === 'tool-calls') {
        stream.provideToolResults([{ toolUseId: 'c', content: 'seen' }], { injectedMessages: [user('bad')] } as any);
      }
      if (event.type === 'usage' && event.round) rounds.push(event.round);
      if (event.type === 'error') throw event.error;
      if (event.type === 'complete') response = event.response;
    }
    expect(sent).toEqual([['good'], ['good', 'bad'], ['(good)', '(bad)']]);
    expect(rounds).toMatchObject([
      { index: 0, altered: { messages: [], injected: [] } },
      { index: 1, altered: { messages: [0], injected: [[0, 0]] } },
    ]);
    expect(response.details.timing).toMatchObject({ attempts: 3, rounds: 2 });
    expect(response.usage).toMatchObject({ inputTokens: 10, outputTokens: 2 });
  });
});

describe('a PDF in a tool result that the API refuses', () => {
  const called = (name: string) => [
    from('Agent', { type: 'tool_use', id: name, name: 'fetch', input: {} }),
    from('User', { type: 'tool_result', toolUseId: name, content: [text('here'), document(name)] }),
  ];
  const outputsIn = ({ input }: Body) => input.flatMap(({ output }) => (output === undefined ? [] : [output]));
  const note = (name: string) => ({ type: 'input_text', text: `[Document ${name}.pdf: application/pdf, ~0KB, not shown to you]` });

  it.each(entryPoints)('%s: it goes again as a note, and in the same form on later turns, in a tool result or a message', async (_name, run) => {
    const outputs: unknown[] = [];
    const sent = serve((body) => { outputs.push(...outputsIn(body)); return undefined; });
    const membrane = membraneOn();
    const history = [from('User', text('go')), ...called('bad')];
    const response = await run(membrane, history);
    expect(response.content).toMatchObject([{ type: 'text', text: 'ok' }]);
    await run(membrane, [...history, from('Agent', text('ok')), user('bad')]);
    expect(sent).toEqual([['bad'], ['(bad)'], ['(bad)', '(bad)']]);
    expect(outputs.slice(1)).toEqual(Array(2).fill([{ type: 'input_text', text: 'here' }, note('bad')]));
  });

  it('the files of messages and tool results are blamed together: one that went through comes back', async () => {
    const sent = serve();
    const membrane = membraneOn();
    const first = [from('User', text('go')), ...called('good1'), user('good2')];
    await membrane.complete(request(first));
    for (let i = 0; i < 2; i++) await membrane.complete(request([...first, from('Agent', text('ok')), from('User', text('more')), ...called('bad')]));
    expect(sent).toEqual([['good1', 'good2'], ['good1', 'good2', 'bad'], ['(good1)', '(good2)', '(bad)'], ['good1', 'good2', '(bad)']]);
  });

  it('a live tool loop goes on with a note', async () => {
    const call = { type: 'function_call', id: 'fc', call_id: 'c', name: 'look', arguments: '{}' };
    const sent = serve((body, n) => (n === 1 ? answer(body, [call]) : undefined));
    const stream = membraneOn().streamYielding(request([user('good')], { tools: [{ name: 'look', description: '', inputSchema: { type: 'object' } }] as any }));
    let completed = false;
    for await (const event of stream) {
      if (event.type === 'tool-calls') stream.provideToolResults([{ toolUseId: 'c', content: [text('here'), document('bad')] as any }]);
      if (event.type === 'error') throw event.error;
      if (event.type === 'complete') completed = true;
    }
    expect(completed).toBe(true);
    expect(sent).toEqual([['good'], ['good', 'bad'], ['(good)', '(bad)']]);
  });
});

describe.each(['complete', 'stream'] as const)('which files stay notes after a refusal, with %s()', (way) => {
  async function turns(histories: string[][], membrane = membraneOn()) {
    const sent = serve();
    for (const names of histories) await membrane[way](request(names.map((name) => user(name))));
    return sent;
  }

  it('a file that went through before comes back on the next turn, and the new one stays a note', async () => {
    expect(await turns([['good'], ['good', 'bad'], ['good', 'bad'], ['good', 'bad']])).toEqual([
      ['good'], ['good', 'bad'], ['(good)', '(bad)'], ['good', '(bad)'], ['good', '(bad)'],
    ]);
  });

  it('where several are new, later turns take one of them at a time, until each is settled', async () => {
    const history = ['good1', 'bad', 'good2'];
    expect(await turns([history, history, history, history, history])).toEqual([
      ['good1', 'bad', 'good2'], ['(good1)', '(bad)', '(good2)'],
      ['(good1)', '(bad)', 'good2'],
      ['(good1)', 'bad', 'good2'], ['(good1)', '(bad)', '(good2)'],
      ['good1', '(bad)', 'good2'],
      ['good1', '(bad)', 'good2'],
    ]);
  });

  it('new files go first, and a suspect waits for a request without one', async () => {
    expect(await turns([['good1', 'bad'], ['good1', 'bad', 'good2'], ['good1', 'bad', 'good2', 'good3'], ['good1', 'bad', 'good2', 'good3'], ['good1', 'bad']])).toEqual([
      ['good1', 'bad'], ['(good1)', '(bad)'],
      ['(good1)', '(bad)', 'good2'],
      ['(good1)', '(bad)', 'good2', 'good3'],
      ['(good1)', 'bad', 'good2', 'good3'], ['(good1)', '(bad)', '(good2)', '(good3)'],
      ['good1', '(bad)'],
    ]);
  });

  it('files that went through before and are then refused together are tried again one at a time', async () => {
    const membrane = membraneOn();
    await turns([['a', 'b']], membrane);
    const refusesB = serve((_body, call) => (refusesB[call - 1]!.includes('b') ? refusal() : undefined));
    for (let i = 0; i < 3; i++) await membrane[way](request([user('a'), user('b')]));
    expect(refusesB).toEqual([['a', 'b'], ['(a)', '(b)'], ['(a)', 'b'], ['(a)', '(b)'], ['a', '(b)']]);
  });

  it('the same file twice in a request is one file', async () => {
    expect(await turns([['bad', 'bad'], ['bad', 'good', 'bad']])).toEqual([['bad', 'bad'], ['(bad)', '(bad)'], ['(bad)', 'good', '(bad)']]);
  });

  it('what one model refuses still goes to another, and a good file beside it is not blamed', async () => {
    const sent: string[] = [];
    // Model x takes every file; y can't read "b".
    vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init: RequestInit) => {
      const body = JSON.parse(String(init.body)) as Body & { model: string };
      sent.push(`${body.model}: ${pdfsIn(body).join(' ')}`);
      return body.model === 'y' && pdfsIn(body).includes('b') ? refusal() : answer(body);
    }));
    const membrane = membraneOn();
    const ask = (model: string, ...names: string[]) => membrane[way](request(names.map((name) => user(name)), { config: { model, maxTokens: 64 } }));
    await ask('y', 'a');
    await ask('x', 'b');
    await ask('y', 'a', 'b');
    await ask('x', 'a', 'b');
    await ask('y', 'a', 'b');
    expect(sent).toEqual(['y: a', 'x: b', 'y: a b', 'y: (a) (b)', 'x: a b', 'y: a (b)']);
  });

  it('the model is the one `providerParams` sets, where it sets one', async () => {
    const membrane = membraneOn();
    const sent = serve((body) => ((body as { model?: string }).model === 'y' ? undefined : answer(body)));
    await membrane[way](request([user('bad')], { providerParams: { model: 'y' } }));
    await membrane[way](request([user('bad')]));
    await membrane[way](request([user('bad')], { providerParams: { model: 'y' } }));
    expect(sent).toEqual([['bad'], ['(bad)'], ['bad'], ['(bad)']]);
  });

  it('a suspect can go beside an older file that was never sent, and both are settled later', async () => {
    const history = ['old', 'good', 'bad'];
    expect(await turns([['good', 'bad'], history, history, history, history])).toEqual([
      ['good', 'bad'], ['(good)', '(bad)'],
      ['old', '(good)', 'bad'], ['(old)', '(good)', '(bad)'],
      ['(old)', '(good)', 'bad'], ['(old)', '(good)', '(bad)'],
      ['(old)', 'good', '(bad)'],
      ['old', 'good', '(bad)'],
    ]);
  });

  it('nothing is held against a file when the request is refused without it too', async () => {
    const membrane = membraneOn();
    serve(() => refusal());
    await expect(membrane.complete(request([user('good')]))).rejects.toThrow();
    await expect(membrane.stream(request([user('good')]))).rejects.toThrow();
    expect(await turns([['good']], membrane)).toEqual([['good']]);
  });

  it('a file the API took before and now refuses becomes a note too', async () => {
    const membrane = membraneOn();
    await turns([['a']], membrane);
    const sent = serve((_body, call) => (call === 1 ? refusal() : undefined));
    await membrane[way](request([user('a')]));
    await membrane[way](request([user('a')]));
    expect(sent).toEqual([['a'], ['(a)'], ['(a)']]);
  });
});

describe('a refusal that is not retried with notes', () => {
  it.each(entryPoints)('%s: another 400', async (_name, run) => {
    const sent = serve(() => refusal({ error: { ...INVALID_FILE, code: 'context_length_exceeded' } }));
    await expect(run(membraneOn(), [user('a')])).rejects.toThrow();
    expect(sent).toEqual([['a']]);
  });

  it.each(entryPoints)('%s: one for a native file, which the formatter did not attach', async (_name, run) => {
    const native = { type: 'message', role: 'user', content: [{ type: 'input_file', filename: 'bad.pdf', file_data: 'x' }] };
    const sent = serve();
    await expect(run(membraneOn(), [{ ...from('User', text('')), metadata: { openaiResponsesItems: [native] } }])).rejects.toThrow('badly formatted');
    expect(sent).toEqual([['bad']]);
  });

  it('one that comes after the stream sent something', async () => {
    const failed = () => sse({ type: 'response.output_text.delta', output_index: 0, content_index: 0, delta: 'Hel' }, { type: 'error', error: INVALID_FILE });
    const sent = serve(failed);
    const chunks: string[] = [];
    await expect(membraneOn().stream(request([user('a')]), { onChunk: (chunk) => { chunks.push(chunk); } })).rejects.toThrow('badly formatted');
    await expect(yielded(membraneOn(), request([user('a')]))).rejects.toThrow('badly formatted');
    expect(chunks).toEqual(['Hel']);
    expect(sent).toEqual([['a'], ['a']]);
  });

  it.each(['before', 'during'] as const)('an abort %s the retry ends the call as aborted', async (when) => {
    const hangs = (signal: AbortSignal) => new Promise<never>((_, reject) => signal.addEventListener('abort', () => reject(signal.reason), { once: true }));
    for (const way of ['complete', 'stream', 'streamYielding'] as const) {
      const controller = new AbortController();
      let calls = 0;
      vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init: RequestInit) => {
        init.signal?.throwIfAborted();
        calls++;
        if (when === 'before' || calls === 2) setTimeout(() => controller.abort(), 0);
        if (calls === 2) return hangs(init.signal!);
        if (when === 'before') await new Promise((resolve) => controller.signal.addEventListener('abort', resolve, { once: true }));
        return refusal();
      }));
      const membrane = membraneOn();
      const options = { signal: controller.signal };
      if (way === 'complete') await expect(membrane.complete(request([user('bad')]), options)).rejects.toMatchObject({ type: 'abort' });
      else if (way === 'stream') expect(await membrane.stream(request([user('bad')]), options)).toMatchObject({ aborted: true, reason: 'user' });
      else {
        const types: string[] = [];
        for await (const event of membrane.streamYielding(request([user('bad')]), options)) types.push(event.type);
        expect(types.at(-1)).toBe('aborted');
      }
      expect(calls).toBe(when === 'before' ? 1 : 2);
      // Nothing was learned, so the next turn finds out for itself.
      const sent = serve();
      await membrane.complete(request([user('bad')]));
      expect(sent).toEqual([['bad'], ['(bad)']]);
    }
  });
});
