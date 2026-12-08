import { describe, it, expect, afterEach, vi } from 'vitest';
import { throwOnStreamErrorFrame } from '../../src/providers/utils.js';
import { MembraneError, classifyError, isOverloadedError } from '../../src/types/errors.js';
import { OpenRouterAdapter } from '../../src/providers/openrouter.js';
import { OpenAIAdapter } from '../../src/providers/openai.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import { stubFetchWithSseLines } from '../helpers/sse-fixtures.js';

afterEach(() => vi.unstubAllGlobals());

const zzRequest = { model: 'zz-model-1', maxTokens: 64, messages: [{ role: 'user', content: 'zz prompt' }] };

function throwsFromFrame(errorPayload: unknown, rawRequest?: unknown): unknown {
  try {
    throwOnStreamErrorFrame({ error: errorPayload }, 'zz-provider-1', rawRequest);
  } catch (thrown) {
    return thrown;
  }
  throw new Error('expected throwOnStreamErrorFrame to throw for this frame');
}

async function rejectionFrom(streaming: Promise<unknown>): Promise<unknown> {
  try {
    await streaming;
  } catch (thrown) {
    return thrown;
  }
  throw new Error('expected the stream to reject');
}

describe('throwOnStreamErrorFrame rate-limit frames', () => {
  it('classifies a numeric 429 code as a retryable rate limit and keeps the provider message', () => {
    const thrown = throwsFromFrame({ code: 429, message: 'zz quota gone for this key' });

    expect(thrown).toBeInstanceOf(MembraneError);
    const membraneError = thrown as MembraneError;
    expect(membraneError.type).toBe('rate_limit');
    expect(membraneError.retryable).toBe(true);
    expect(membraneError.httpStatus).toBe(429);
    expect(membraneError.message).toContain('zz quota gone for this key');
    expect(membraneError.message).toContain('zz-provider-1 stream error (429)');
  });

  it('classifies a 429 carried as a string code', () => {
    const thrown = throwsFromFrame({ code: '429', message: 'zz quota gone' }) as MembraneError;

    expect(thrown.type).toBe('rate_limit');
    expect(thrown.retryable).toBe(true);
  });

  it('classifies a 429 carried on status rather than code', () => {
    const thrown = throwsFromFrame({ status: 429, message: 'zz quota gone' }) as MembraneError;

    expect(thrown.type).toBe('rate_limit');
    expect(thrown.retryable).toBe(true);
  });

  it('classifies a rate-limit-shaped type with no numeric code at all', () => {
    const thrown = throwsFromFrame({ type: 'rate_limit_error', message: 'zz slow down' }) as MembraneError;

    expect(thrown.type).toBe('rate_limit');
    expect(thrown.retryable).toBe(true);
    expect(thrown.message).toContain('rate_limit_error');
  });

  it('classifies a Gemini-shaped RESOURCE_EXHAUSTED status', () => {
    const thrown = throwsFromFrame({ status: 'RESOURCE_EXHAUSTED', message: 'zz quota gone' }) as MembraneError;

    expect(thrown.type).toBe('rate_limit');
    expect(thrown.retryable).toBe(true);
  });

  it('preserves retry metadata carried in seconds, milliseconds, or a duration string', () => {
    const seconds = throwsFromFrame({ code: 429, message: 'zz slow down', retry_after: 30 }) as MembraneError;
    const milliseconds = throwsFromFrame({ code: 429, message: 'zz slow down', retryAfterMs: 1500 }) as MembraneError;
    const duration = throwsFromFrame({ code: 429, message: 'zz slow down', retryDelay: '45s' }) as MembraneError;

    expect(seconds.retryAfterMs).toBe(30_000);
    expect(milliseconds.retryAfterMs).toBe(1_500);
    expect(duration.retryAfterMs).toBe(45_000);
  });

  it('leaves retryAfterMs unset when the frame carries no retry metadata', () => {
    const thrown = throwsFromFrame({ code: 429, message: 'zz slow down' }) as MembraneError;

    expect(thrown.retryAfterMs).toBeUndefined();
  });
});

describe('throwOnStreamErrorFrame server-class frames', () => {
  it('classifies a 5xx code as a retryable server error carrying its status', () => {
    const thrown = throwsFromFrame({ code: 503, message: 'zz backend fell over' }) as MembraneError;

    expect(thrown.type).toBe('server');
    expect(thrown.retryable).toBe(true);
    expect(thrown.httpStatus).toBe(503);
    expect(thrown.message).toContain('zz backend fell over');
  });

  it('classifies an overloaded-shaped type with no code onto the overloaded schedule', () => {
    const thrown = throwsFromFrame({ type: 'overloaded_error', message: 'zz capacity gone' }) as MembraneError;

    expect(thrown.type).toBe('server');
    expect(thrown.retryable).toBe(true);
    expect(thrown.httpStatus).toBe(529);
    expect(isOverloadedError(thrown.toErrorInfo())).toBe(true);
  });
});

describe('throwOnStreamErrorFrame auth frames', () => {
  it('classifies 401 as non-retryable auth', () => {
    const thrown = throwsFromFrame({ code: 401, message: 'zz key rejected' }) as MembraneError;

    expect(thrown.type).toBe('auth');
    expect(thrown.retryable).toBe(false);
    expect(thrown.message).toContain('zz key rejected');
  });

  it('classifies 403 as non-retryable auth', () => {
    const thrown = throwsFromFrame({ code: 403, message: 'zz key forbidden' }) as MembraneError;

    expect(thrown.type).toBe('auth');
    expect(thrown.retryable).toBe(false);
  });

  it('classifies an auth-shaped type with no numeric code', () => {
    const thrown = throwsFromFrame({ type: 'invalid_api_key', message: 'zz key rejected' }) as MembraneError;

    expect(thrown.type).toBe('auth');
    expect(thrown.retryable).toBe(false);
  });
});

describe('throwOnStreamErrorFrame unclassified frames', () => {
  it('types an explicit 400 while preserving its unrecognized provider code', () => {
    const thrown = throwsFromFrame({ code: 400, type: 'zz_unrecognized_frame_1', message: 'zz malformed tool schema' });

    expect(thrown).toBeInstanceOf(MembraneError);
    expect(thrown).toMatchObject({ type: 'invalid_request', retryable: false, httpStatus: 400, providerErrorCode: 'zz_unrecognized_frame_1' });
    const generic = thrown as MembraneError;
    expect(generic.message).toContain('400');
    expect(generic.message).toContain('zz_unrecognized_frame_1');
    expect(generic.message).toContain('zz malformed tool schema');
  });

  it('falls back to the serialized payload when the frame carries no message', () => {
    const thrown = throwsFromFrame({ zzDetail1: 'zz opaque payload' }) as Error;

    expect(thrown.message).toContain('zz opaque payload');
  });
});

describe('throwOnStreamErrorFrame payload fidelity', () => {
  it('attaches the raw frame and the raw request to a classified error', () => {
    const thrown = throwsFromFrame({ code: 429, message: 'zz quota gone' }, zzRequest) as MembraneError;

    expect(JSON.stringify(thrown.rawError)).toContain('zz quota gone');
    expect(thrown.rawRequest).toBe(zzRequest);
  });
});

describe('throwOnStreamErrorFrame non-error frames (pinned)', () => {
  it('ignores frames that carry no error payload', () => {
    expect(() => throwOnStreamErrorFrame({ choices: [{ delta: { content: 'zz text' } }] }, 'zz-provider-1')).not.toThrow();
    expect(() => throwOnStreamErrorFrame({ candidates: [{ content: { parts: [] } }] }, 'zz-provider-1')).not.toThrow();
    expect(() => throwOnStreamErrorFrame({}, 'zz-provider-1')).not.toThrow();
    expect(() => throwOnStreamErrorFrame({ error: null }, 'zz-provider-1')).not.toThrow();
    expect(() => throwOnStreamErrorFrame('zz-not-an-object', 'zz-provider-1')).not.toThrow();
    expect(() => throwOnStreamErrorFrame(null, 'zz-provider-1')).not.toThrow();
  });
});

describe('classified stream errors reaching an adapter caller', () => {
  it('normalizes a status-only 429 frame as a retryable rate limit through OpenRouter', async () => {
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"content":"partial "}}]}',
      '{"error":{"status":429,"message":"zz quota exhausted for this key"}}',
    ]);
    const adapter = new OpenRouterAdapter({ apiKey: 'zz-key' });
    const chunks: string[] = [];

    const thrown = await rejectionFrom(
      adapter.stream(zzRequest as any, { onChunk: (chunk: string) => chunks.push(chunk) } as any),
    );

    const normalized = classifyError(thrown);
    expect(normalized.type).toBe('rate_limit');
    expect(normalized.retryable).toBe(true);
    expect(normalized.message).toContain('zz quota exhausted for this key');
    expect(chunks).toEqual(['partial ']);
  });

  it('normalizes a type-only auth frame as non-retryable auth through OpenAI', async () => {
    stubFetchWithSseLines([
      '{"error":{"type":"invalid_api_key","message":"zz key rejected mid-stream"}}',
    ]);
    const adapter = new OpenAIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzRequest as any, { onChunk: () => {} } as any));

    const normalized = classifyError(thrown);
    expect(normalized.type).toBe('auth');
    expect(normalized.retryable).toBe(false);
    expect(normalized.message).toContain('zz key rejected mid-stream');
  });

  it('carries the raw request through to the caller-visible error (pinned)', async () => {
    stubFetchWithSseLines(['{"error":{"status":429,"message":"zz quota exhausted for this key"}}']);
    const adapter = new OpenRouterAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzRequest as any, { onChunk: () => {} } as any));

    expect((thrown as MembraneError).rawRequest).toMatchObject({ model: 'zz-model-1' });
  });

  it('still completes a normal stream (pinned)', async () => {
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"content":"zz hello"}}]}',
      '{"choices":[{"delta":{},"finish_reason":"stop"}]}',
      '[DONE]',
    ]);
    const adapter = new OpenRouterAdapter({ apiKey: 'zz-key' });
    const chunks: string[] = [];

    await adapter.stream(zzRequest as any, { onChunk: (chunk: string) => chunks.push(chunk) } as any);

    expect(chunks).toEqual(['zz hello']);
  });
});

const zzResponsesRequest = {
  model: 'zz-model-1',
  maxTokens: 64,
  messages: [{ type: 'message', role: 'user', content: 'zz prompt' }],
};

function responsesFailedFrame(errorPayload: unknown): string {
  return JSON.stringify({
    type: 'response.failed',
    response: { id: 'resp_zz1', status: 'failed', output: [], error: errorPayload },
  });
}

async function responsesStreamCategory(dataLines: string[]): Promise<{ type: string; retryable: boolean; message: string }> {
  stubFetchWithSseLines(dataLines);
  const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });
  const thrown = await rejectionFrom(adapter.stream(zzResponsesRequest as any, { onChunk: () => {} } as any));
  const normalized = classifyError(thrown);
  return { type: normalized.type, retryable: normalized.retryable, message: normalized.message };
}

describe('OpenAI Responses API error frames keep their classification', () => {
  it('classifies an overloaded-shaped response.failed as retryable server-class', async () => {
    const normalized = await responsesStreamCategory([
      responsesFailedFrame({ code: 'overloaded_error', message: 'zz responses capacity gone' }),
    ]);

    expect(normalized.type).toBe('server');
    expect(normalized.retryable).toBe(true);
    expect(normalized.message).toContain('zz responses capacity gone');
  });

  it('classifies a permission-shaped response.failed as non-retryable auth', async () => {
    const normalized = await responsesStreamCategory([
      responsesFailedFrame({ code: 'permission_denied', message: 'zz responses key forbidden' }),
    ]);

    expect(normalized.type).toBe('auth');
    expect(normalized.retryable).toBe(false);
    expect(normalized.message).toContain('zz responses key forbidden');
  });

  it('classifies a throttle-shaped error event as a retryable rate limit', async () => {
    const normalized = await responsesStreamCategory([
      JSON.stringify({ type: 'error', code: 'too_many_requests', message: 'zz responses stream throttled' }),
    ]);

    expect(normalized.type).toBe('rate_limit');
    expect(normalized.retryable).toBe(true);
    expect(normalized.message).toContain('zz responses stream throttled');
  });

  it('still fails loudly on a response.failed carrying no error payload (pinned)', async () => {
    stubFetchWithSseLines([
      JSON.stringify({ type: 'response.failed', response: { id: 'resp_zz2', status: 'failed', output: [] } }),
    ]);
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzResponsesRequest as any, { onChunk: () => {} } as any));

    expect(thrown).toBeInstanceOf(Error);
    expect((thrown as Error).message).toContain('OpenAI Responses API');
  });

  it('leaves a normal Responses stream untouched (pinned)', async () => {
    stubFetchWithSseLines([
      JSON.stringify({ type: 'response.output_item.added', output_index: 0, item: { type: 'message', id: 'msg_zz1', role: 'assistant', status: 'in_progress', content: [] } }),
      JSON.stringify({ type: 'response.output_text.delta', output_index: 0, content_index: 0, item_id: 'msg_zz1', delta: 'zz hello' }),
      JSON.stringify({ type: 'response.completed', response: { id: 'resp_zz3', model: 'zz-model-1', status: 'completed', output: [{ type: 'message', id: 'msg_zz1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'zz hello' }] }], usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 } } }),
    ]);
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });
    const chunks: string[] = [];

    const result: any = await adapter.stream(zzResponsesRequest as any, { onChunk: (chunk: string) => chunks.push(chunk) } as any);

    expect(chunks).toEqual(['zz hello']);
    expect(result.stopReason).toBe('end_turn');
  });
});

/** The Responses API can carry an error object in a 200: on the streaming terminal frame (`response.completed`/`response.incomplete`) and in a non-streaming body. */
function jsonResponseStub(payload: unknown): void {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(
      new Response(JSON.stringify(payload), { status: 200, headers: { 'Content-Type': 'application/json' } }),
    ),
  );
}

describe('OpenAI Responses API terminal-response errors keep their classification', () => {
  it('classifies an error on the terminal stream frame (response.incomplete)', async () => {
    stubFetchWithSseLines([
      JSON.stringify({
        type: 'response.incomplete',
        response: {
          id: 'resp_zz4',
          model: 'zz-model-1',
          status: 'incomplete',
          output: [],
          error: { code: 'overloaded_error', message: 'zz terminal capacity gone' },
        },
      }),
    ]);
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzResponsesRequest as any, { onChunk: () => {} } as any));

    const normalized = classifyError(thrown);
    expect(normalized.type).toBe('server');
    expect(normalized.retryable).toBe(true);
    expect(normalized.message).toContain('zz terminal capacity gone');
  });

  it('classifies an error on a non-streaming 200 body', async () => {
    jsonResponseStub({
      id: 'resp_zz5',
      model: 'zz-model-1',
      status: 'failed',
      output: [],
      error: { code: 'too_many_requests', message: 'zz completion throttled' },
    });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any));

    const normalized = classifyError(thrown);
    expect(normalized.type).toBe('rate_limit');
    expect(normalized.retryable).toBe(true);
    expect(normalized.message).toContain('zz completion throttled');
  });

  it('does not call a non-streaming failure a stream error', async () => {
    jsonResponseStub({
      id: 'resp_zz6',
      model: 'zz-model-1',
      status: 'failed',
      output: [],
      error: { code: 'too_many_requests', message: 'zz completion throttled' },
    });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any));

    expect((thrown as Error).message).toContain('OpenAI Responses API response error');
    expect((thrown as Error).message).not.toContain('stream error');
  });

  it('leaves a clean non-streaming response untouched (pinned)', async () => {
    jsonResponseStub({
      id: 'resp_zz7',
      model: 'zz-model-1',
      status: 'completed',
      output: [{ type: 'message', id: 'msg_zz7', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'zz hello' }] }],
      usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 },
    });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const result: any = await adapter.complete(zzResponsesRequest as any);

    expect(result.content[0].text).toBe('zz hello');
  });
});

/**
 * OpenAI's policy blocks (`cyber_policy`, `bio_policy`,
 * `misalignment_policy_violation`) arrive as a failure carrying the structured
 * code, beside the type `invalid_request`: in-band, or as the body of an HTTP
 * 400 (or 403). Only that code makes it a policy refusal.
 */
describe('OpenAI policy refusals (cyber_policy and its family)', () => {
  const policyText = 'This content was flagged for possible cybersecurity risk. zz';

  async function responsesStreamError(dataLines: string[]): Promise<MembraneError> {
    stubFetchWithSseLines(dataLines);
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });
    const thrown = await rejectionFrom(adapter.stream(zzResponsesRequest as any, { onChunk: () => {} } as any));
    expect(thrown).toBeInstanceOf(MembraneError);
    return thrown as MembraneError;
  }

  function httpErrorStub(status: number, payload: unknown, headers: Record<string, string> = {}): void {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async () =>
        new Response(JSON.stringify(payload), { status, headers: { 'Content-Type': 'application/json', ...headers } })),
    );
  }

  function expectPolicyRefusal(error: MembraneError, code = 'cyber_policy', text = policyText): void {
    expect(error.type).toBe('safety');
    expect(error.retryable).toBe(false);
    expect(error.providerErrorCode).toBe(code);
    expect(error.message).toContain(text);
    const info = classifyError(error);
    expect(info.type).toBe('safety');
    expect(info.retryable).toBe(false);
    expect(info.providerErrorCode).toBe(code);
  }

  it('types response.failed with error.code cyber_policy as a non-retryable safety refusal', async () => {
    expectPolicyRefusal(await responsesStreamError([
      responsesFailedFrame({ code: 'cyber_policy', message: policyText }),
    ]));
  });

  it('types a top-level error event with code cyber_policy as a safety refusal', async () => {
    expectPolicyRefusal(await responsesStreamError([
      JSON.stringify({ type: 'error', code: 'cyber_policy', message: policyText, param: null }),
    ]));
  });

  it('types an error event with a nested error carrying code cyber_policy as a safety refusal', async () => {
    expectPolicyRefusal(await responsesStreamError([
      JSON.stringify({ type: 'error', error: { type: 'invalid_request', code: 'cyber_policy', message: policyText, param: null } }),
    ]));
  });

  it('types a non-streaming 200 body with error.code cyber_policy as a safety refusal', async () => {
    jsonResponseStub({ id: 'resp_zz8', model: 'zz-model-1', status: 'failed', output: [], error: { code: 'cyber_policy', message: policyText } });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any));

    expect(thrown).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(thrown as MembraneError);
  });

  it('types bio_policy and misalignment_policy_violation in response.failed as safety refusals', async () => {
    expectPolicyRefusal(await responsesStreamError([
      responsesFailedFrame({ code: 'bio_policy', message: 'zz flagged for possible biological risk' }),
    ]), 'bio_policy', 'zz flagged for possible biological risk');
    expectPolicyRefusal(await responsesStreamError([
      responsesFailedFrame({ code: 'misalignment_policy_violation', message: 'zz misalignment block' }),
    ]), 'misalignment_policy_violation', 'zz misalignment block');
  });

  it('types an HTTP 400 body with code cyber_policy as safety, keeping the status (Responses stream and complete)', async () => {
    const body = { error: { type: 'invalid_request', code: 'cyber_policy', message: policyText, param: null } };
    httpErrorStub(400, body);
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const streamed = await rejectionFrom(adapter.stream(zzResponsesRequest as any, { onChunk: () => {} } as any));
    expect(streamed).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(streamed as MembraneError);
    expect((streamed as MembraneError).httpStatus).toBe(400);

    const completed = await rejectionFrom(adapter.complete(zzResponsesRequest as any));
    expect(completed).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(completed as MembraneError);
    expect((completed as MembraneError).httpStatus).toBe(400);
  });

  it('types an HTTP 400 body with code bio_policy as safety through Chat Completions', async () => {
    httpErrorStub(400, { error: { type: 'invalid_request_error', code: 'bio_policy', message: 'zz biological risk', param: null } });
    const adapter = new OpenAIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.complete(zzRequest as any));

    expect(thrown).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(thrown as MembraneError, 'bio_policy', 'zz biological risk');
    expect((thrown as MembraneError).httpStatus).toBe(400);
  });

  it('types an HTTP 403 body with code misalignment_policy_violation as safety, not auth', async () => {
    httpErrorStub(403, { error: { type: 'invalid_request', code: 'misalignment_policy_violation', message: 'zz misalignment block', param: null } });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzResponsesRequest as any, { onChunk: () => {} } as any));

    expect(thrown).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(thrown as MembraneError, 'misalignment_policy_violation', 'zz misalignment block');
    expect((thrown as MembraneError).httpStatus).toBe(403);
  });

  it('types a Chat Completions in-band error frame with code cyber_policy as safety', async () => {
    stubFetchWithSseLines([
      JSON.stringify({ error: { type: 'invalid_request', code: 'cyber_policy', message: policyText, param: null } }),
    ]);
    const adapter = new OpenAIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzRequest as any, { onChunk: () => {} } as any));

    expect(thrown).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(thrown as MembraneError);
  });

  it('types an OpenRouter choices[0].error with code cyber_policy as safety', async () => {
    stubFetchWithSseLines([
      '{"choices":[{"delta":{"content":"partial "}}]}',
      JSON.stringify({ choices: [{ delta: {}, finish_reason: 'error', error: { code: 'cyber_policy', message: policyText } }] }),
    ]);
    const adapter = new OpenRouterAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzRequest as any, { onChunk: () => {} } as any));

    expect(thrown).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(thrown as MembraneError);
  });

  it('types an OpenRouter error wrapping an upstream cyber_policy body in metadata.raw as safety (HTTP 400 and in-band)', async () => {
    const wrapped = {
      error: {
        code: 400,
        message: 'Provider returned error',
        metadata: { provider_name: 'OpenAI', raw: JSON.stringify({ error: { type: 'invalid_request_error', code: 'cyber_policy', message: policyText } }) },
      },
    };
    const adapter = new OpenRouterAdapter({ apiKey: 'zz-key' });

    httpErrorStub(400, wrapped);
    const http = await rejectionFrom(adapter.complete(zzRequest as any)) as MembraneError;
    expect(http).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(http, 'cyber_policy', 'Provider returned error');
    expect(http.httpStatus).toBe(400);

    stubFetchWithSseLines([JSON.stringify(wrapped)]);
    const inBand = await rejectionFrom(adapter.stream(zzRequest as any, { onChunk: () => {} } as any)) as MembraneError;
    expect(inBand).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(inBand, 'cyber_policy', 'Provider returned error');
  });

  it('types an in-band policy frame as safety even when it carries a numeric status', async () => {
    stubFetchWithSseLines([
      JSON.stringify({ error: { code: 'cyber_policy', status: 429, message: policyText } }),
    ]);
    const adapter = new OpenAIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.stream(zzRequest as any, { onChunk: () => {} } as any)) as MembraneError;

    expect(thrown).toBeInstanceOf(MembraneError);
    expectPolicyRefusal(thrown);
    expect(thrown.httpStatus).toBe(429);
  });

  it('keeps a retry delay stated beside the nested error of a Responses error event', async () => {
    const error = await responsesStreamError([
      JSON.stringify({ type: 'error', retry_after: 9, error: { code: 'cyber_policy', message: policyText } }),
    ]);

    expectPolicyRefusal(error);
    expect(error.retryAfterMs).toBe(9000);
  });

  it('keeps a retry_after_ms from an HTTP policy body, and prefers a Retry-After header to a body delay', async () => {
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    httpErrorStub(400, { error: { code: 'cyber_policy', message: policyText, retry_after_ms: 1500 } });
    const fromBody = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expectPolicyRefusal(fromBody);
    expect(fromBody.retryAfterMs).toBe(1500);

    // An HTTP body's error-object retryAfterMs is not read.
    httpErrorStub(400, { error: { code: 'cyber_policy', message: policyText, retryAfterMs: 1500 } });
    const camel = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expectPolicyRefusal(camel);
    expect(camel.retryAfterMs).toBeUndefined();

    httpErrorStub(400, { error: { code: 'cyber_policy', message: policyText, retry_after: 9 } }, { 'Retry-After': '3' });
    const fromHeader = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expectPolicyRefusal(fromHeader);
    expect(fromHeader.retryAfterMs).toBe(3000);
  });

  it('applies the same HTTP status gating through Chat Completions (403 misalignment is safety, 429 cyber_policy is rate_limit)', async () => {
    const adapter = new OpenAIAdapter({ apiKey: 'zz-key' });

    httpErrorStub(403, { error: { type: 'invalid_request_error', code: 'misalignment_policy_violation', message: 'zz misalignment block' } });
    const forbidden = await rejectionFrom(adapter.complete(zzRequest as any)) as MembraneError;
    expectPolicyRefusal(forbidden, 'misalignment_policy_violation', 'zz misalignment block');
    expect(forbidden.httpStatus).toBe(403);

    httpErrorStub(429, { error: { type: 'invalid_request_error', code: 'cyber_policy', message: policyText } });
    const limited = await rejectionFrom(adapter.complete(zzRequest as any)) as MembraneError;
    expect(limited).toBeInstanceOf(MembraneError);
    expect(limited.type).toBe('rate_limit');
    expect(limited.httpStatus).toBe(429);
  });

  it('keeps a stated retry delay on an in-band policy refusal', async () => {
    const error = await responsesStreamError([
      JSON.stringify({ type: 'error', error: { type: 'invalid_request', code: 'cyber_policy', message: policyText, retry_after: 7 } }),
    ]);

    expectPolicyRefusal(error);
    expect(error.retryAfterMs).toBe(7000);
  });

  it('keeps a stated retry delay on a flat Responses error event carrying a policy code', async () => {
    const error = await responsesStreamError([
      JSON.stringify({ type: 'error', code: 'bio_policy', message: 'zz biological risk', retry_after: 9 }),
    ]);

    expectPolicyRefusal(error, 'bio_policy', 'zz biological risk');
    expect(error.retryAfterMs).toBe(9000);
  });

  it('never takes a Responses error event\'s own type or root code as the code when it has a nested error', async () => {
    const stringError = await responsesStreamError([
      JSON.stringify({ type: 'error', error: 'zz request failed' }),
    ]);
    expect(stringError.type).toBe('unknown');
    expect(stringError.providerErrorCode).toBeUndefined();
    expect(stringError.message).toContain('zz request failed');

    const rootCode = await responsesStreamError([
      JSON.stringify({ type: 'error', code: 'cyber_policy', error: { message: 'zz nested failure' } }),
    ]);
    expect(rootCode.type).toBe('unknown');
    expect(rootCode.providerErrorCode).toBeUndefined();
  });

  it('treats a Responses error event as nested only when its error is an object or a non-blank string', async () => {
    // A present but empty, blank or non-string, non-object `error` is no nested error: the event is flat.
    for (const error of ['', '   ', false, 0, true, 1]) {
      const thrown = await responsesStreamError([
        JSON.stringify({ type: 'error', error, code: 'cyber_policy', message: policyText }),
      ]);
      expectPolicyRefusal(thrown);
    }
  });

  it('keeps a Responses error event\'s root message beside its nested error, but never its root code', async () => {
    const credit = await responsesStreamError([
      JSON.stringify({ type: 'error', error: {}, message: 'Your credit balance is too low' }),
    ]);
    expect(credit.type).toBe('auth');
    expect(credit.message).toContain('Your credit balance is too low');
    expect((credit.rawError as { message?: string }).message).toBe('Your credit balance is too low');

    const withCode = await responsesStreamError([
      JSON.stringify({ type: 'error', error: {}, code: 'cyber_policy', message: 'zz root message' }),
    ]);
    expect(withCode.type).toBe('unknown');
    expect(withCode.providerErrorCode).toBeUndefined();
    expect(Object.keys(withCode.rawError as object).sort()).toEqual(['error', 'message']);
  });

  it('uses a Responses error event\'s root message only when its nested error has no text of its own', async () => {
    // The nested error's own text (`message`, `Message`, `detail`, or a string `error`) describes and
    // types the error; a generic root message beside it changes neither.
    const credit = 'Your credit balance is too low';
    for (const error of [{ Message: credit }, { detail: credit }, credit]) {
      const thrown = await responsesStreamError([
        JSON.stringify({ type: 'error', error, message: 'zz request failed' }),
      ]);
      expect(thrown.type).toBe('auth');
      expect(thrown.retryable).toBe(false);
      expect(thrown.message).toContain(credit);
      expect(thrown.message).not.toContain('zz request failed');
    }
    // Nor does a root account refusal retype a string error's own text.
    const rootCredit = await responsesStreamError([
      JSON.stringify({ type: 'error', error: 'zz request failed', message: credit }),
    ]);
    expect(rootCredit.type).toBe('unknown');
    expect(rootCredit.message).not.toContain(credit);
  });

  it('keeps a Responses error event\'s nested error unchanged in rawError when the root message describes it', async () => {
    const thrown = await responsesStreamError([
      JSON.stringify({ type: 'error', error: { param: 'zz' }, message: 'Your credit balance is too low' }),
    ]);
    expect(thrown.type).toBe('auth');
    expect(thrown.message).toContain('Your credit balance is too low');
    expect(thrown.rawError).toEqual({ error: { param: 'zz' }, message: 'Your credit balance is too low' });
  });

  it('does not describe or rate-limit a Chat Completions or OpenRouter frame\'s error object by its root message', async () => {
    // Only a Responses `error` event forwards its root `message` onto its nested error, so on
    // these adapters "rate limit exceeded" at the root neither describes nor types the error.
    const cases: Array<[Record<string, unknown>, string]> = [
      [{ error: {}, message: 'rate limit exceeded' }, 'unknown'],
      [{ error: { Message: 'Your credit balance is too low' }, message: 'rate limit exceeded' }, 'auth'],
      [{ error: { detail: 'zz request failed' }, message: 'rate limit exceeded' }, 'unknown'],
    ];
    const adapters = [() => new OpenAIAdapter({ apiKey: 'zz-key' }), () => new OpenRouterAdapter({ apiKey: 'zz-key' })];
    for (const makeAdapter of adapters) {
      for (const [frame, type] of cases) {
        stubFetchWithSseLines([JSON.stringify(frame)]);
        const thrown = await rejectionFrom(makeAdapter().stream(zzRequest as any, { onChunk: () => {} } as any)) as MembraneError;
        expect(thrown).toBeInstanceOf(MembraneError);
        expect(thrown.type).toBe(type);
        expect(thrown.retryable).toBe(false);
        expect(thrown.retryAfterMs).toBeUndefined();
        expect(thrown.message).not.toContain('rate limit exceeded');
      }
    }
  });

  it('reads each of the six retry field names on a flat Responses error event, and adds no undefined keys to rawError', async () => {
    const cases: Array<[Record<string, unknown>, number]> = [
      [{ retry_after: 2 }, 2000],
      [{ retryAfter: 3 }, 3000],
      [{ retry_after_ms: 4000 }, 4000],
      [{ retryAfterMs: 5000 }, 5000],
      [{ retryDelay: '6s' }, 6000],
      [{ retry_delay: '7s' }, 7000],
    ];
    for (const [delay, expected] of cases) {
      const error = await responsesStreamError([
        JSON.stringify({ type: 'error', code: 'bio_policy', message: 'zz biological risk', ...delay }),
      ]);
      expectPolicyRefusal(error, 'bio_policy', 'zz biological risk');
      expect(error.retryAfterMs).toBe(expected);
    }

    const plain = await responsesStreamError([
      JSON.stringify({ type: 'error', code: 'bio_policy', message: 'zz biological risk' }),
    ]);
    expect(Object.keys((plain.rawError as { error: object }).error).sort()).toEqual(['code', 'message']);
  });

  it('reads a flat Responses error event\'s details[].retryDelay', async () => {
    const error = await responsesStreamError([
      JSON.stringify({ type: 'error', code: 'bio_policy', message: 'zz biological risk', details: [{ retryDelay: '90s' }] }),
    ]);
    expectPolicyRefusal(error, 'bio_policy', 'zz biological risk');
    expect(error.retryAfterMs).toBe(90000);
  });

  it('does not read retryAfterMs, retryDelay or retry_delay from a non-2xx HTTP body\'s error object', async () => {
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    for (const delay of [{ retryAfterMs: 1000 }, { retryDelay: '21s' }, { retry_delay: 23 }]) {
      httpErrorStub(429, { error: { type: 'rate_limit_error', message: 'zz slow down', ...delay } });
      const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
      expect(thrown.type).toBe('rate_limit');
      expect(thrown.retryAfterMs).toBeUndefined();

      httpErrorStub(429, { retry_after: 90, error: { type: 'rate_limit_error', message: 'zz slow down', ...delay } });
      const withRoot = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
      expect(withRoot.retryAfterMs).toBe(90000);
    }
  });

  it('takes an HTTP 429\'s prose "retry after N seconds" delay over its error object\'s retryAfterMs', async () => {
    httpErrorStub(429, { error: { message: 'Please retry after 90 seconds.', retryAfterMs: 1000 } });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expect(thrown.type).toBe('rate_limit');
    expect(thrown.retryAfterMs).toBe(90000);
  });

  it('types an HTTP 400 policy code as safety even when its message reads as an account refusal', async () => {
    httpErrorStub(400, { error: { type: 'invalid_request_error', code: 'cyber_policy', message: 'Your credit balance is too low' } });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expectPolicyRefusal(thrown, 'cyber_policy', 'Your credit balance is too low');
  });

  it('matches a policy code exactly: a case variant or a longer code is not a policy refusal', async () => {
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    for (const code of ['CYBER_POLICY', 'cyber_policy_preview']) {
      httpErrorStub(400, { error: { type: 'invalid_request_error', code, message: 'zz prompt rejected' } });
      const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
      expect(thrown.type).toBe('invalid_request');
      expect(thrown.providerErrorCode).toBe(code);
    }
  });

  it('leaves an HTTP 429 or 503 carrying cyber_policy to its status type', async () => {
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });
    const body = { error: { type: 'invalid_request', code: 'cyber_policy', message: policyText, param: null } };

    httpErrorStub(429, body);
    const limited = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expect(limited).toBeInstanceOf(MembraneError);
    expect(limited.type).toBe('rate_limit');
    expect(limited.retryable).toBe(true);
    expect(limited.httpStatus).toBe(429);

    httpErrorStub(503, body);
    const unavailable = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expect(unavailable).toBeInstanceOf(MembraneError);
    expect(unavailable.type).toBe('server');
    expect(unavailable.retryable).toBe(true);
    expect(unavailable.httpStatus).toBe(503);
  });

  it('leaves an HTTP 403 carrying cyber_policy (not misalignment_policy_violation) as auth', async () => {
    httpErrorStub(403, { error: { type: 'invalid_request', code: 'cyber_policy', message: policyText, param: null } });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;

    expect(thrown.type).toBe('auth');
    expect(thrown.httpStatus).toBe(403);
  });

  it('leaves an ordinary invalid_request (a bad parameter) as invalid_request', async () => {
    const error = await responsesStreamError([
      JSON.stringify({ type: 'error', error: { type: 'invalid_request_error', code: null, message: "zz Unsupported parameter: 'temperature'.", param: 'temperature' } }),
    ]);

    expect(error.type).toBe('invalid_request');
    expect(error.retryable).toBe(false);
    expect(error.providerErrorCode).toBe('invalid_request_error');
  });

  it('does not read cyber_policy out of message text with no structured code', async () => {
    const error = await responsesStreamError([
      JSON.stringify({ type: 'error', error: { type: 'invalid_request_error', message: `zz cyber_policy: ${policyText}` } }),
    ]);

    expect(error.type).toBe('invalid_request');
    expect(error.providerErrorCode).toBe('invalid_request_error');
  });

  it('does not read cyber_policy out of a type field, or out of a response.failed message', async () => {
    const byType = await responsesStreamError([
      JSON.stringify({ type: 'error', error: { type: 'cyber_policy', message: 'zz bad value' } }),
    ]);
    expect(byType.type).toBe('unknown');
    expect(byType.providerErrorCode).toBe('cyber_policy');

    const byMessage = await responsesStreamError([
      responsesFailedFrame({ code: 'invalid_value', message: `cyber_policy ${policyText}` }),
    ]);
    expect(byMessage.type).toBe('unknown');
    expect(byMessage.providerErrorCode).toBe('invalid_value');
  });

  it('leaves an HTTP 400 with cyber_policy only in its type or message as invalid_request, and a codeless 403 as auth', async () => {
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    httpErrorStub(400, { error: { type: 'cyber_policy', message: 'zz bad value' } });
    const byType = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expect(byType.type).toBe('invalid_request');
    expect(byType.providerErrorCode).toBe('cyber_policy');

    httpErrorStub(400, { error: { type: 'invalid_request_error', code: null, message: `zz cyber_policy: ${policyText}` } });
    const byMessage = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expect(byMessage.type).toBe('invalid_request');
    expect(byMessage.providerErrorCode).toBe('invalid_request_error');

    httpErrorStub(403, { error: { type: 'permission_error', message: 'zz project lacks access' } });
    const forbidden = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
    expect(forbidden.type).toBe('auth');
  });

  it('leaves invalid_prompt and content_policy_violation on an HTTP 400 as invalid_request', async () => {
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    for (const code of ['invalid_prompt', 'content_policy_violation']) {
      httpErrorStub(400, { error: { type: 'invalid_request_error', code, message: 'zz prompt rejected' } });
      const thrown = await rejectionFrom(adapter.complete(zzResponsesRequest as any)) as MembraneError;
      expect(thrown.type).toBe('invalid_request');
      expect(thrown.providerErrorCode).toBe(code);
    }
  });

  it('leaves a refusal content part as a refusal stop, not an error', async () => {
    jsonResponseStub({
      id: 'resp_zz9',
      model: 'zz-model-1',
      status: 'completed',
      output: [{ type: 'message', id: 'msg_zz9', role: 'assistant', status: 'completed', content: [{ type: 'refusal', refusal: 'zz I cannot help with that.' }] }],
      usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 },
    });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const result: any = await adapter.complete(zzResponsesRequest as any);

    expect(result.stopReason).toBe('refusal');
  });

  it('leaves incomplete_details.reason content_filter as a refusal stop, not an error', async () => {
    jsonResponseStub({
      id: 'resp_zz10',
      model: 'zz-model-1',
      status: 'incomplete',
      incomplete_details: { reason: 'content_filter' },
      output: [{ type: 'message', id: 'msg_zz10', role: 'assistant', status: 'incomplete', content: [{ type: 'output_text', text: 'zz partial' }] }],
      usage: { input_tokens: 3, output_tokens: 2, total_tokens: 5 },
    });
    const adapter = new OpenAIResponsesAPIAdapter({ apiKey: 'zz-key' });

    const result: any = await adapter.complete(zzResponsesRequest as any);

    expect(result.stopReason).toBe('refusal');
  });
});
