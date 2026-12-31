import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AnthropicAdapter,
  type AnthropicAdapterConfig,
  type ProviderRequest,
  type RateLimitHeadersReport,
} from '../../src/index.js';

const MODEL = 'claude-sonnet-4-6';
const request: ProviderRequest = {
  model: MODEL,
  maxTokens: 32,
  messages: [{ role: 'user', content: [{ type: 'text', text: 'private prompt' }] }],
};
const cachedRequest: ProviderRequest = {
  ...request,
  system: [{ type: 'text', text: 'policy', cache_control: { type: 'ephemeral', ttl: '1h' } }],
};
const message = {
  id: 'msg_test', type: 'message', role: 'assistant', model: 'claude-served-model',
  content: [{ type: 'text', text: 'hello back' }], stop_reason: 'end_turn', stop_sequence: null,
  usage: { input_tokens: 10, output_tokens: 2 },
};
const QUOTA = {
  'anthropic-ratelimit-unified-status': 'allowed',
  'anthropic-ratelimit-unified-5h-utilization': '0.42',
  'anthropic-ratelimit-unified-5h-reset': '1790000000',
  'anthropic-ratelimit-unified-7d_opus-utilization': '0.07',
};
const OTHER = {
  'set-cookie': ['session=secret', 'other=secret'],
  'anthropic-organization-id': 'org-secret',
  'request-id': 'req_test',
  'x-echoed-authorization': 'Bearer secret',
};

type Answer = (res: ServerResponse, req: IncomingMessage) => void;

const ok: Answer = (res) => {
  res.writeHead(200, { ...QUOTA, ...OTHER, 'content-type': 'application/json' });
  res.end(JSON.stringify(message));
};
const refused = (status: number, type: string, headers: Record<string, string> = {}): Answer => (res) => {
  res.writeHead(status, { ...QUOTA, ...OTHER, ...headers, 'content-type': 'application/json' });
  res.end(JSON.stringify({ type: 'error', error: { type, message: `refused with ${status}` } }));
};
const sse = (events: Array<{ type: string }>) =>
  events.map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
const HEAD = [
  { type: 'message_start', message: { ...message, content: [], stop_reason: null } },
  { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
  { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'hello back' } },
];
const TAIL = [
  { type: 'content_block_stop', index: 0 },
  { type: 'message_delta', delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 2 } },
  { type: 'message_stop' },
];
const streamed: Answer = (res) => {
  res.writeHead(200, { ...QUOTA, ...OTHER, 'content-type': 'text/event-stream' });
  res.end(sse([...HEAD, ...TAIL]));
};

let server: Server;
let baseURL: string;
let answers: Answer[];
let authorizations: Array<string | undefined>;
let adapters: AnthropicAdapter[];

beforeEach(async () => {
  answers = [];
  authorizations = [];
  adapters = [];
  server = createServer((req, res) => {
    req.resume();
    req.on('end', () => {
      authorizations.push(req.headers.authorization);
      const answer = answers.shift();
      if (answer) answer(res, req);
      else refused(500, 'api_error')(res, req);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  baseURL = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterEach(async () => {
  for (const adapter of adapters) adapter.cacheKeepalive?.stop();
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
});

const AUTH: Array<[string, AnthropicAdapterConfig]> = [
  ['an API key', { apiKey: 'test-key' }],
  ['a static token', { authToken: 'test-token' }],
  ['a credential resolver', { credentials: () => ({ token: 'test-token' }) }],
];
const LANES = ['complete', 'stream'] as const;
type Lane = (typeof LANES)[number];

function adapterFor(config: AnthropicAdapterConfig, Adapter = AnthropicAdapter): AnthropicAdapter {
  const adapter = new Adapter({ baseURL, cacheKeepalive: { enabled: false }, ...config });
  adapters.push(adapter);
  return adapter;
}

function call(adapter: AnthropicAdapter, lane: Lane, chunks: string[] = [], signal?: AbortSignal, sent = request) {
  return lane === 'stream'
    ? adapter.stream(sent, { onChunk: (chunk) => chunks.push(chunk) }, { signal })
    : adapter.complete(sent, { signal });
}

const success = (lane: Lane) => (lane === 'stream' ? streamed : ok);

describe.each(LANES)('onRateLimitHeaders on %s', (lane) => {
  it.each(AUTH)('reports a successful answer once, with %s', async (_name, auth) => {
    const reports: RateLimitHeadersReport[] = [];
    answers = [success(lane)];
    const chunks: string[] = [];
    const response = await call(adapterFor({ ...auth, onRateLimitHeaders: (r) => { reports.push(r); } }), lane, chunks);

    expect(reports).toEqual([{ model: MODEL, status: 200, headers: QUOTA }]);
    expect(response.content).toMatchObject([{ type: 'text', text: 'hello back' }]);
    if (lane === 'stream') expect(chunks).toEqual(['hello back']);
  });

  it.each(AUTH)('reports an error answer once and leaves its classification, with %s', async (_name, auth) => {
    const reports: RateLimitHeadersReport[] = [];
    answers = [refused(429, 'rate_limit_error', { 'retry-after': '7' })];
    const pending = call(adapterFor({ ...auth, onRateLimitHeaders: (r) => { reports.push(r); } }), lane);

    await expect(pending).rejects.toMatchObject({
      type: 'rate_limit', httpStatus: 429, retryable: true, retryAfterMs: 7000,
      message: expect.stringContaining('refused with 429'),
    });
    expect(reports).toEqual([{ model: MODEL, status: 429, headers: { ...QUOTA, 'retry-after': '7' } }]);
  });

  it('reports a 401 and the answer to its retry', async () => {
    const reports: RateLimitHeadersReport[] = [];
    answers = [refused(401, 'authentication_error'), success(lane)];
    await call(adapterFor({
      credentials: ({ forceRefresh }) => ({ token: forceRefresh ? 'fresh' : 'expired' }),
      onRateLimitHeaders: (r) => { reports.push(r); },
    }), lane);

    expect(reports.map((r) => r.status)).toEqual([401, 200]);
    expect(authorizations).toEqual(['Bearer expired', 'Bearer fresh']);
  });

  it('reports each answer with the tag of the credential its request was sent with', async () => {
    const reports: RateLimitHeadersReport[] = [];
    const sentHeaders: string[] = [];
    let current = { token: 'old-token', tag: 'old-tag' };
    const replaceThen = (answer: Answer): Answer => (res, req) => {
      sentHeaders.push(JSON.stringify(req.headers));
      current = { token: 'new-token', tag: 'new-tag' };
      answer(res, req);
    };
    const adapter = adapterFor({ credentials: () => current, onRateLimitHeaders: (r) => { reports.push(r); } });

    answers = [replaceThen(success(lane))];
    await call(adapter, lane);
    expect(reports).toEqual([{ model: MODEL, status: 200, headers: QUOTA, credentialTag: 'old-tag' }]);

    current = { token: 'old-token', tag: 'old-tag' };
    answers = [replaceThen(refused(401, 'authentication_error')), success(lane)];
    await call(adapter, lane);
    expect(reports.slice(1).map((r) => [r.status, r.credentialTag])).toEqual([[401, 'old-tag'], [200, 'new-tag']]);
    expect(authorizations).toEqual(['Bearer old-token', 'Bearer old-token', 'Bearer new-token']);
    expect(sentHeaders.join()).not.toContain('old-tag');
  });

  it('keeps the tag read with the token when the token is replaced before the request goes out', async () => {
    const reports: RateLimitHeadersReport[] = [];
    let current = { token: 'old-token', tag: 'old-tag' };
    answers = [success(lane)];
    await call(adapterFor({
      credentials: async () => {
        const read = current;
        current = { token: 'new-token', tag: 'new-tag' };
        await new Promise((resolve) => setTimeout(resolve, 5));
        return read;
      },
      onRateLimitHeaders: (r) => { reports.push(r); },
    }), lane);

    expect(authorizations).toEqual(['Bearer old-token']);
    expect(reports.map((r) => r.credentialTag)).toEqual(['old-tag']);
  });

  it('keeps the tags of two concurrent calls apart, a 401 and its resend included', async () => {
    const reports: RateLimitHeadersReport[] = [];
    let resolved = 0;
    const adapter = adapterFor({
      credentials: ({ forceRefresh }) => {
        const name = forceRefresh ? 'a-fresh' : ['a', 'b'][resolved++]!;
        return { token: `token-${name}`, tag: `tag-${name}` };
      },
      onRateLimitHeaders: (r) => { reports.push(r); },
    });
    const callFor = (model: string) => call(adapter, lane, [], undefined, { ...request, model });
    // Call b goes out while a waits for its 401, and is answered only after a's resend.
    let answerA!: () => void;
    let answerB!: () => void;
    let arrived!: () => void;
    const aArrived = new Promise<void>((resolve) => { arrived = resolve; });
    answers = [
      (res, req) => { answerA = () => refused(401, 'authentication_error')(res, req); arrived(); },
      (res, req) => { answerB = () => success(lane)(res, req); answerA(); },
      (res, req) => { success(lane)(res, req); answerB(); },
    ];
    const a = callFor('claude-model-a');
    await aArrived;
    await Promise.all([a, callFor('claude-model-b')]);

    expect(authorizations).toEqual(['Bearer token-a', 'Bearer token-b', 'Bearer token-a-fresh']);
    const seenBy = (model: string) => reports.filter((r) => r.model === model).map((r) => [r.status, r.credentialTag]);
    expect(seenBy('claude-model-a')).toEqual([[401, 'tag-a'], [200, 'tag-a-fresh']]);
    expect(seenBy('claude-model-b')).toEqual([[200, 'tag-b']]);
    expect(reports).toHaveLength(3);
  });

  it.each([
    ['throws', () => { throw new Error('observer failed'); }],
    ['rejects', () => Promise.reject(new Error('observer failed'))],
    ['never settles', () => new Promise<void>(() => {})],
    ['empties the headers it is given', (r: RateLimitHeadersReport) => {
      for (const name of Object.keys(r.headers)) delete r.headers[name];
    }],
  ])('a callback that %s changes neither a reply nor an error', async (_name, observe) => {
    let calls = 0;
    const adapter = adapterFor({ apiKey: 'test-key', onRateLimitHeaders: (r) => { calls++; return observe(r); } });
    answers = [success(lane), refused(429, 'rate_limit_error', { 'retry-after': '7' })];

    await expect(call(adapter, lane)).resolves.toMatchObject({ content: [{ type: 'text', text: 'hello back' }] });
    await expect(call(adapter, lane)).rejects.toMatchObject({ type: 'rate_limit', retryAfterMs: 7000 });
    expect(calls).toBe(2);
  });

  it('reports an answer that carries none of the headers', async () => {
    const reports: RateLimitHeadersReport[] = [];
    answers = [(res) => { res.writeHead(503, OTHER); res.end('unavailable'); }];
    await expect(call(adapterFor({ apiKey: 'test-key', onRateLimitHeaders: (r) => { reports.push(r); } }), lane))
      .rejects.toMatchObject({ httpStatus: 503 });
    expect(reports).toEqual([{ model: MODEL, status: 503, headers: {} }]);
  });

  it('reports nothing for a request aborted before an answer', async () => {
    const reports: RateLimitHeadersReport[] = [];
    const controller = new AbortController();
    answers = [() => controller.abort()];
    await expect(call(
      adapterFor({ apiKey: 'test-key', onRateLimitHeaders: (r) => { reports.push(r); } }), lane, [], controller.signal,
    )).rejects.toMatchObject({ type: 'abort' });
    expect(reports).toEqual([]);
  });

  it('works through a subclass that passes the config on', async () => {
    class DerivedAdapter extends AnthropicAdapter {
      constructor(config: AnthropicAdapterConfig = {}) {
        super({ ...config });
      }
    }
    const reports: RateLimitHeadersReport[] = [];
    answers = [success(lane)];
    await call(adapterFor({ apiKey: 'test-key', onRateLimitHeaders: (r) => { reports.push(r); } }, DerivedAdapter), lane);
    expect(reports).toHaveLength(1);
  });
});

// A resolver's calls skip this SDK guard with or without the option.
describe.each(AUTH.filter(([, auth]) => !auth.credentials))('with %s, the option leaves a call as it is', (_name, auth) => {
  const optionOffAndOn = () => {
    const reports: RateLimitHeadersReport[] = [];
    return { reports, adapters: [adapterFor(auth), adapterFor({ ...auth, onRateLimitHeaders: (r) => { reports.push(r); } })] };
  };

  it.each([
    ['any model', MODEL, 30_000],
    ['a model with a lower limit of its own', 'claude-opus-4-20250514', 9_000],
  ])('a complete too long to go unstreamed is refused before it is sent, for %s', async (_case, model, maxTokens) => {
    const { reports, adapters: both } = optionOffAndOn();
    for (const adapter of both) {
      await expect(adapter.complete({ ...request, model, maxTokens })).rejects.toThrow('Streaming is strongly recommended');
    }
    expect(authorizations).toEqual([]);
    expect(reports).toEqual([]);
  });

  it('a stream that long is sent', async () => {
    const { reports, adapters: both } = optionOffAndOn();
    answers = [streamed, streamed];
    for (const adapter of both) await call(adapter, 'stream', [], undefined, { ...request, maxTokens: 30_000 });
    expect(reports).toHaveLength(1);
  });

  it.each(LANES)('%s sends the same headers, the timeout it states included', async (lane) => {
    const sent: IncomingMessage['headers'][] = [];
    const record: Answer = (res, req) => { sent.push(req.headers); success(lane)(res, req); };
    answers = [record, record];
    for (const adapter of optionOffAndOn().adapters) await call(adapter, lane);
    expect(sent[0]).toMatchObject({ 'x-stainless-timeout': '600' });
    expect(sent[1]).toEqual(sent[0]);
  });

  it.each(LANES)('%s goes through the same fetch when the global one is replaced later', async (lane) => {
    const real = fetch;
    const through: string[] = [];
    const { adapters: both } = optionOffAndOn();
    answers = [success(lane), success(lane)];
    vi.stubGlobal('fetch', (...args: Parameters<typeof fetch>) => { through.push('replacement'); return real(...args); });
    try {
      const counts: number[] = [];
      for (const adapter of both) {
        through.length = 0;
        await call(adapter, lane);
        counts.push(through.length);
      }
      expect(counts[1]).toBe(counts[0]);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

it('reports a stream when its headers arrive, and an abort after that still ends it', async () => {
  const controller = new AbortController();
  const reports: RateLimitHeadersReport[] = [];
  const chunks: string[] = [];
  let chunksAtReport: number | undefined;
  answers = [(res) => {
    res.writeHead(200, { ...QUOTA, 'content-type': 'text/event-stream' });
    res.write(sse(HEAD));
  }];
  const adapter = adapterFor({
    apiKey: 'test-key',
    onRateLimitHeaders: (r) => { reports.push(r); chunksAtReport = chunks.length; },
  });
  await expect(adapter.stream(request, {
    onChunk: (chunk) => { chunks.push(chunk); controller.abort(); },
  }, { signal: controller.signal })).rejects.toMatchObject({ type: 'abort' });

  expect(chunksAtReport).toBe(0);
  expect(chunks).toEqual(['hello back']);
  expect(reports).toHaveLength(1);
});

it.each(AUTH)('reports each answer to a cache keepalive, its retries included, with %s', async (_name, auth) => {
  const reports: RateLimitHeadersReport[] = [];
  let refreshed!: () => void;
  const done = new Promise<void>((resolve) => { refreshed = resolve; });
  answers = [streamed, refused(529, 'overloaded_error', { 'retry-after-ms': '1' }), ok];
  const adapter = adapterFor({
    ...auth,
    onRateLimitHeaders: (r) => { reports.push(r); },
    cacheKeepalive: {
      refreshAfterMs: 1, checkIntervalMs: 5,
      onCall: () => { adapter.cacheKeepalive?.stop(); refreshed(); },
    },
  });
  await adapter.stream(cachedRequest, { onChunk: () => {} });
  await done;

  expect(reports.map(({ model, status }) => [model, status])).toEqual([[MODEL, 200], [MODEL, 529], [MODEL, 200]]);
});

it('reports a cache keepalive with the tag of the credential each of its requests was sent with', async () => {
  const reports: RateLimitHeadersReport[] = [];
  let sends = 0;
  let refreshed!: () => void;
  const done = new Promise<void>((resolve) => { refreshed = resolve; });
  answers = [streamed, refused(529, 'overloaded_error', { 'retry-after-ms': '1' }), ok];
  const adapter = adapterFor({
    credentials: () => { sends++; return { token: `token-${sends}`, tag: `tag-${sends}` }; },
    onRateLimitHeaders: (r) => { reports.push(r); },
    cacheKeepalive: {
      refreshAfterMs: 1, checkIntervalMs: 5,
      onCall: () => { adapter.cacheKeepalive?.stop(); refreshed(); },
    },
  });
  await adapter.stream(cachedRequest, { onChunk: () => {} });
  await done;

  expect(authorizations).toEqual(['Bearer token-1', 'Bearer token-2', 'Bearer token-3']);
  expect(reports.map((r) => r.credentialTag)).toEqual(['tag-1', 'tag-2', 'tag-3']);
});
