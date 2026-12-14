import { afterEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { AnthropicAdapter } from '../../src/providers/anthropic.js';
import type {
  ProviderAdapter,
  ProviderRequest,
  ProviderRequestOptions,
  ProviderResponse,
  StreamCallbacks,
} from '../../src/types/index.js';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const request = {
  messages: [{ participant: 'User', cacheBreakpoint: true, content: [{ type: 'text' as const, text: 'hello' }] }],
  config: { model: 'claude-sonnet-4-5', maxTokens: 64 },
  toolMode: 'native' as const,
  cacheMarkers: 'cm-owned' as const,
};

function swallowHookErrors(options?: ProviderRequestOptions): ProviderRequestOptions {
  const hook = options?.onRequest;
  return {
    ...options,
    onRequest: (raw: unknown) => {
      try { hook?.(raw as never); } catch { }
    },
  } as ProviderRequestOptions;
}

class SwallowingAnthropicAdapter extends AnthropicAdapter {
  override complete(req: ProviderRequest, options?: ProviderRequestOptions) {
    return super.complete(req, swallowHookErrors(options));
  }
  override stream(req: ProviderRequest, callbacks: StreamCallbacks, options?: ProviderRequestOptions) {
    return super.stream(req, callbacks, swallowHookErrors(options));
  }
}

const anthropicMessage = () => new Response(JSON.stringify({
  id: 'msg_test', type: 'message', role: 'assistant', model: 'claude-sonnet-4-5',
  content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', stop_sequence: null,
  usage: { input_tokens: 1, output_tokens: 1 },
}), { headers: { 'content-type': 'application/json' } });

describe.each([
  ['AnthropicAdapter', () => new AnthropicAdapter({ apiKey: 'test-key', cacheKeepalive: { enabled: false } })],
  ['a decorator that swallows onRequest errors', () => new SwallowingAnthropicAdapter({ apiKey: 'test-key', cacheKeepalive: { enabled: false } })],
] as const)('wire-request receipt consumer throws: %s', (_name, create) => {
  it.each(['complete', 'stream'] as const)('%s surfaces the consumer error and sends nothing', async (method) => {
    const fetchMock = vi.fn().mockImplementation(async () => anthropicMessage());
    vi.stubGlobal('fetch', fetchMock);
    const failure = new Error('receipt consumer has no draft to submit');
    const membrane = new Membrane(create(), { formatter: new NativeFormatter() });
    const call = membrane[method]({ ...request, onCacheWireReceipt: () => { throw failure; } });
    await expect(call).rejects.toThrow(failure.message);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it.each(['complete', 'stream'] as const)('%s ends at once with a consumer error that reads as retryable, never retried', async (method) => {
    const fetchMock = vi.fn().mockImplementation(async () => anthropicMessage());
    vi.stubGlobal('fetch', fetchMock);
    const failure = Object.assign(new Error('zz receipt sink reset'), { code: 'ECONNRESET' });
    const onError = vi.fn(async () => 'retry' as const);
    const membrane = new Membrane(create(), {
      formatter: new NativeFormatter(),
      retry: { maxRetries: 3, retryDelayMs: 1, maxRetryDelayMs: 2 },
      hooks: { onError },
    });
    await expect(membrane[method]({ ...request, onCacheWireReceipt: () => { throw failure; } })).rejects.toThrow(failure.message);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(onError).not.toHaveBeenCalled();
  });

  it('leaves calls whose receipt consumer succeeds untouched', async () => {
    const fetchMock = vi.fn().mockImplementation(async () => anthropicMessage());
    vi.stubGlobal('fetch', fetchMock);
    const receipts: unknown[] = [];
    const result = await new Membrane(create(), { formatter: new NativeFormatter() })
      .complete({ ...request, onCacheWireReceipt: (receipt) => receipts.push(receipt) });
    expect(result.content).toEqual([{ type: 'text', text: 'ok' }]);
    expect(receipts).toHaveLength(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe('wire-request receipt guard on a generic adapter', () => {
  class WireBasisAdapter implements ProviderAdapter {
    readonly name = 'wire-basis';
    readonly cacheReceiptBasis = 'wire-request' as const;
    sent = 0;
    supportsModel(): boolean { return true; }
    private async send(options?: ProviderRequestOptions): Promise<ProviderResponse> {
      try { options?.onRequest?.({ model: 'm', messages: [] }); } catch { }
      if (options?.signal?.aborted) throw new Error('aborted before send');
      this.sent++;
      return { content: [{ type: 'text', text: 'ok' }], stopReason: 'end_turn', usage: { inputTokens: 1, outputTokens: 1 }, model: 'm', raw: {} } as ProviderResponse;
    }
    complete(_req: ProviderRequest, options?: ProviderRequestOptions) { return this.send(options); }
    stream(_req: ProviderRequest, _callbacks: StreamCallbacks, options?: ProviderRequestOptions) { return this.send(options); }
  }

  it('aborts through the signal and rethrows the consumer\'s error, not retryable, with the original as cause', async () => {
    const adapter = new WireBasisAdapter();
    const failure = new Error('receipt consumer exploded');
    await expect(new Membrane(adapter, { formatter: new NativeFormatter() })
      .stream({ ...request, onCacheWireReceipt: () => { throw failure; } }))
      .rejects.toMatchObject({ message: failure.message, retryable: false, cause: failure });
    expect(adapter.sent).toBe(0);
  });

  it('passes the caller signal through, still abortable by the caller', async () => {
    const adapter = new WireBasisAdapter();
    const controller = new AbortController();
    controller.abort();
    await expect(new Membrane(adapter, { formatter: new NativeFormatter() })
      .complete({ ...request, onCacheWireReceipt: () => {} }, { signal: controller.signal })).rejects.toThrow();
    expect(adapter.sent).toBe(0);
  });

  it.each(['complete', 'stream'] as const)('%s lets go of the caller signal once the call ends', async (method) => {
    const controller = new AbortController();
    const added = vi.spyOn(controller.signal, 'addEventListener');
    const removed = vi.spyOn(controller.signal, 'removeEventListener');
    let seen: AbortSignal | undefined;
    const adapter = new WireBasisAdapter();
    const original = adapter.complete.bind(adapter);
    adapter.complete = (req, options) => { seen = options?.signal; return original(req, options); };
    adapter.stream = (req, _callbacks, options) => { seen = options?.signal; return original(req, options); };
    await new Membrane(adapter, { formatter: new NativeFormatter() })[method]({ ...request, onCacheWireReceipt: () => {} }, { signal: controller.signal });
    const follows = added.mock.calls.filter(([type]) => type === 'abort').map(([, listener]) => listener);
    expect(follows.length).toBeGreaterThan(0);
    for (const listener of follows) expect(removed.mock.calls.some(([type, l]) => type === 'abort' && l === listener)).toBe(true);
    expect(seen).not.toBe(controller.signal);
    expect(seen?.aborted).toBe(false);
  });

  it('lets go of the caller signal when the adapter throws before returning its promise', async () => {
    const controller = new AbortController();
    const added = vi.spyOn(controller.signal, 'addEventListener');
    const removed = vi.spyOn(controller.signal, 'removeEventListener');
    const adapter = new WireBasisAdapter();
    adapter.complete = () => { throw new Error('zz threw synchronously'); };
    await expect(new Membrane(adapter, { formatter: new NativeFormatter(), retry: { maxRetries: 0 } })
      .complete({ ...request, onCacheWireReceipt: () => {} }, { signal: controller.signal })).rejects.toThrow();
    const follows = added.mock.calls.filter(([type]) => type === 'abort').map(([, listener]) => listener);
    expect(follows.length).toBeGreaterThan(0);
    for (const listener of follows) expect(removed.mock.calls.some(([type, l]) => type === 'abort' && l === listener)).toBe(true);
  });

  describe('a stream\'s second attempt still follows the caller', () => {
    const reset = () => new TypeError('fetch failed', { cause: Object.assign(new Error('read ECONNRESET'), { code: 'ECONNRESET' }) });
    /** Attempt 1 fails as `first` says; attempt 2 waits on its signal, and reports whether it was aborted. */
    class SecondAttemptAdapter implements ProviderAdapter {
      readonly name = 'second-attempt';
      readonly cacheReceiptBasis = 'wire-request' as const;
      attempts = 0;
      secondAborted: boolean | undefined;
      onSecond?: () => void;
      constructor(private first: 'reset' | 'refusal') {}
      supportsModel(): boolean { return true; }
      complete(): Promise<ProviderResponse> { throw new Error('not used'); }
      async stream(_req: ProviderRequest, _callbacks: StreamCallbacks, options?: ProviderRequestOptions): Promise<ProviderResponse> {
        options?.onRequest?.({ model: 'm', messages: [] });
        this.attempts++;
        if (this.attempts === 1) {
          if (this.first === 'reset') throw reset();
          return { content: [{ type: 'text', text: 'no' }], stopReason: 'refusal', usage: { inputTokens: 1, outputTokens: 1 }, raw: { stop_reason: 'refusal' } } as unknown as ProviderResponse;
        }
        const signal = options!.signal!;
        this.onSecond?.();
        this.secondAborted = await new Promise<boolean>((resolve) => {
          if (signal.aborted) return resolve(true);
          const timer = setTimeout(() => resolve(false), 400);
          signal.addEventListener('abort', () => { clearTimeout(timer); resolve(true); }, { once: true });
        });
        if (this.secondAborted) throw signal.reason;
        return { content: [{ type: 'text', text: 'ok' }], stopReason: 'end_turn', usage: { inputTokens: 1, outputTokens: 1 }, raw: {} } as ProviderResponse;
      }
    }
    const membraneFor = (adapter: ProviderAdapter) =>
      new Membrane(adapter, { formatter: new NativeFormatter(), retry: { maxRetries: 2, retryDelayMs: 1, maxRetryDelayMs: 2 } });

    it('stream(): a caller abort during the retry after a reset reaches it', async () => {
      const adapter = new SecondAttemptAdapter('reset');
      const controller = new AbortController();
      adapter.onSecond = () => setTimeout(() => controller.abort(new Error('zz caller stopped')), 20);
      const result = await membraneFor(adapter).stream({ ...request, onCacheWireReceipt: () => {} }, { signal: controller.signal });
      expect(result).toMatchObject({ aborted: true });
      expect(adapter.attempts).toBe(2);
      expect(adapter.secondAborted).toBe(true);
    });

    it.each(['reset', 'refusal'] as const)('streamYielding(): cancel() during the attempt after a %s reaches it', async (first) => {
      const adapter = new SecondAttemptAdapter(first);
      const stream = membraneFor(adapter).streamYielding({ ...request, onCacheWireReceipt: () => {} }, { refusalRetries: 1 });
      adapter.onSecond = () => setTimeout(() => stream.cancel(), 20);
      for await (const _event of stream) { /* drain */ }
      expect(adapter.attempts).toBe(2);
      expect(adapter.secondAborted).toBe(true);
    });
  });

  it('aborts the adapter\'s signal when the caller aborts mid-call', async () => {
    const controller = new AbortController();
    let seen: AbortSignal | undefined;
    const adapter = new WireBasisAdapter();
    adapter.complete = async (_req, options) => {
      seen = options?.signal;
      controller.abort(new Error('caller stopped'));
      throw options?.signal?.reason;
    };
    await expect(new Membrane(adapter, { formatter: new NativeFormatter(), retry: { maxRetries: 0 } })
      .complete({ ...request, onCacheWireReceipt: () => {} }, { signal: controller.signal })).rejects.toThrow();
    expect(seen).not.toBe(controller.signal);
    expect(seen?.aborted).toBe(true);
    expect((seen?.reason as Error).message).toBe('caller stopped');
  });

  it('does not touch the signal when no receipt consumer is registered', async () => {
    let seen: AbortSignal | undefined;
    const adapter = new WireBasisAdapter();
    const original = adapter.complete.bind(adapter);
    adapter.complete = (req, options) => { seen = options?.signal; return original(req, options); };
    const controller = new AbortController();
    await new Membrane(adapter, { formatter: new NativeFormatter() }).complete(request, { signal: controller.signal });
    expect(seen).toBe(controller.signal);
  });
});
