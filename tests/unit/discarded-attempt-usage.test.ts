/** A refused attempt is a completed, billed provider call: full input tokens plus the refusal's output. */

import { describe, it, expect } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import type {
  ProviderAdapter,
  ProviderRequest,
  ProviderRequestOptions,
  ProviderResponse,
  StreamCallbacks,
} from '../../src/types/provider.js';
import type { NormalizedRequest, StreamEvent } from '../../src/types/index.js';

const REFUSED_USAGE = { inputTokens: 700, outputTokens: 70, thinkingTokens: 40 };
const SURVIVING_USAGE = { inputTokens: 700, outputTokens: 30 };

class BilledRefusingAdapter implements ProviderAdapter {
  readonly name = 'zz-billed-refusing';
  calls = 0;

  /** `usages`: what each refused call reports, in order; REFUSED_USAGE where it names none. */
  constructor(private refusals: number, private usages: Array<Record<string, unknown>> = []) {}

  supportsModel(): boolean {
    return true;
  }

  private response(refusing: boolean): ProviderResponse {
    return {
      content: [{ type: 'text', text: refusing ? 'zz refused' : 'zz answer' }],
      stopReason: refusing ? 'refusal' : 'end_turn',
      usage: refusing ? { ...(this.usages[this.calls - 1] ?? REFUSED_USAGE) } : { ...SURVIVING_USAGE },
      raw: { response: { stop_reason: refusing ? 'refusal' : 'end_turn' } },
    } as unknown as ProviderResponse;
  }

  async complete(): Promise<ProviderResponse> {
    this.calls++;
    return this.response(this.calls <= this.refusals);
  }

  async stream(
    _request: ProviderRequest,
    callbacks: StreamCallbacks,
    _options?: ProviderRequestOptions,
  ): Promise<ProviderResponse> {
    this.calls++;
    const refusing = this.calls <= this.refusals;
    callbacks.onChunk?.(refusing ? 'zz refused' : 'zz answer');
    return this.response(refusing);
  }
}

function createRequest(): NormalizedRequest {
  return {
    messages: [{ participant: 'User', content: [{ type: 'text', text: 'zz hello' }] }],
    toolMode: 'native',
    tools: [{ name: 'zz_noop', description: 'zz no-op', inputSchema: { type: 'object', properties: {} } }],
    config: { model: 'zz-model', maxTokens: 100 },
  };
}

describe('complete() refusal retries report discarded spend', () => {
  it('sums the abandoned attempt into details.usage.discardedAttempts', async () => {
    const adapter = new BilledRefusingAdapter(1);
    const response = await new Membrane(adapter).complete(createRequest(), { refusalRetries: 1 });

    expect(adapter.calls).toBe(2);
    expect(response.usage).toMatchObject(SURVIVING_USAGE);
    expect(response.details.usage.discardedAttempts).toMatchObject({
      attempts: 1,
      inputTokens: 700,
      outputTokens: 70,
      thinkingTokens: 40,
    });
  });

  it('sums MULTIPLE discarded attempts', async () => {
    const adapter = new BilledRefusingAdapter(2);
    const response = await new Membrane(adapter).complete(createRequest(), { refusalRetries: 2 });

    expect(adapter.calls).toBe(3);
    expect(response.details.usage.discardedAttempts).toMatchObject({
      attempts: 2,
      inputTokens: 1400,
      outputTokens: 140,
      thinkingTokens: 80,
    });
  });

  it('a reported zero thinking count is kept as zero, an absent one stays absent, and a mix sums the reported', async () => {
    const zero = await new Membrane(new BilledRefusingAdapter(1, [{ inputTokens: 700, outputTokens: 70, thinkingTokens: 0 }])).complete(createRequest(), { refusalRetries: 1 });
    expect(zero.details.usage.discardedAttempts).toMatchObject({ attempts: 1, outputTokens: 70, thinkingTokens: 0 });
    const none = await new Membrane(new BilledRefusingAdapter(1, [{ inputTokens: 700, outputTokens: 70 }])).complete(createRequest(), { refusalRetries: 1 });
    expect(none.details.usage.discardedAttempts).toMatchObject({ attempts: 1, outputTokens: 70 });
    expect('thinkingTokens' in none.details.usage.discardedAttempts!).toBe(false);
    const mixed = await new Membrane(new BilledRefusingAdapter(2, [{ inputTokens: 700, outputTokens: 70 }, { inputTokens: 700, outputTokens: 70, thinkingTokens: 40 }])).complete(createRequest(), { refusalRetries: 2 });
    expect(mixed.details.usage.discardedAttempts).toMatchObject({ attempts: 2, outputTokens: 140, thinkingTokens: 40 });
  });

  it('on a priced model, the discarded spend is priced on its output count, which the thinking count is inside of', async () => {
    const request = { ...createRequest(), config: { model: 'gpt-5.6-sol', maxTokens: 100 } };
    const response = await new Membrane(new BilledRefusingAdapter(1)).complete(request, { refusalRetries: 1 });
    const discarded = response.details.usage.discardedAttempts!;
    expect(discarded).toMatchObject({ attempts: 1, inputTokens: 700, outputTokens: 70, thinkingTokens: 40 });
    // gpt-5.6-sol: 4 USD/M in, 20 USD/M out. 700 in + 70 out = 0.0042; adding the 40 thinking tokens again would make 0.0050.
    expect(discarded.estimatedCost?.total).toBeCloseTo(0.0042, 6);
    expect(discarded.estimatedCost?.output).toBeCloseTo(0.0014, 6);
  });

  it('leaves discardedAttempts unset when nothing was discarded', async () => {
    const adapter = new BilledRefusingAdapter(0);
    const response = await new Membrane(adapter).complete(createRequest(), { refusalRetries: 2 });
    expect(response.details.usage.discardedAttempts).toBeUndefined();
  });
});

describe('streamYielding() refusal retries report discarded spend', () => {
  async function collect(stream: AsyncIterable<StreamEvent>) {
    const events: StreamEvent[] = [];
    for await (const ev of stream) events.push(ev);
    return events;
  }

  it('carries the discarded attempt into the completed response details', async () => {
    const adapter = new BilledRefusingAdapter(1);
    const events = await collect(
      new Membrane(adapter).streamYielding(createRequest(), { refusalRetries: 1 }),
    );

    const complete = events.find((e) => e.type === 'complete');
    expect(complete).toBeDefined();
    const response = (complete as { response: import('../../src/types/index.js').NormalizedResponse }).response;

    expect(adapter.calls).toBe(2);
    expect(response.usage).toMatchObject(SURVIVING_USAGE);
    expect(response.details.usage.discardedAttempts).toMatchObject({
      attempts: 1,
      inputTokens: 700,
      outputTokens: 70,
      thinkingTokens: 40,
    });
  });

  it('two refused streamed attempts are both kept, and the one thinking count reported is the sum', async () => {
    const adapter = new BilledRefusingAdapter(2, [{ inputTokens: 700, outputTokens: 70, thinkingTokens: 40 }, { inputTokens: 700, outputTokens: 70 }]);
    const events = await collect(new Membrane(adapter).streamYielding(createRequest(), { refusalRetries: 2 }));
    const complete = events.find((e) => e.type === 'complete');
    const response = (complete as { response: import('../../src/types/index.js').NormalizedResponse }).response;
    expect(adapter.calls).toBe(3);
    expect(response.details.usage.discardedAttempts).toMatchObject({ attempts: 2, inputTokens: 1400, outputTokens: 140, thinkingTokens: 40 });
  });

  it('two refused streamed attempts that both report a thinking count sum them', async () => {
    const adapter = new BilledRefusingAdapter(2, [{ inputTokens: 700, outputTokens: 70, thinkingTokens: 40 }, { inputTokens: 700, outputTokens: 70, thinkingTokens: 30 }]);
    const events = await collect(new Membrane(adapter).streamYielding(createRequest(), { refusalRetries: 2 }));
    const complete = events.find((e) => e.type === 'complete');
    const response = (complete as { response: import('../../src/types/index.js').NormalizedResponse }).response;
    expect(adapter.calls).toBe(3);
    expect(response.details.usage.discardedAttempts).toMatchObject({ attempts: 2, inputTokens: 1400, outputTokens: 140, thinkingTokens: 70 });
  });
});
