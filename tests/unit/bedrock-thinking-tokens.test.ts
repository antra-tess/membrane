/**
 * Bedrock's Messages responses carry the same usage shape as Anthropic's, so
 * output_tokens_details.thinking_tokens is read the same way: a number is the
 * count, whole or in message_delta; anything else is no count.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { BedrockAdapter } from '../../src/providers/bedrock.js';
import { chunkFrame, streamBody } from '../helpers/bedrock-event-stream.js';

afterEach(() => { vi.unstubAllGlobals(); });

const adapter = () => new BedrockAdapter({ accessKeyId: 'test-key', secretAccessKey: 'test-secret', region: 'us-west-2' });
const request = { model: 'anthropic.claude-sonnet-4-5-20250929-v1:0', messages: [{ role: 'user', content: 'hi' }], maxTokens: 100 } as any;

function stubWhole(usage: unknown): void {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({
    id: 'msg_r', type: 'message', role: 'assistant', model: 'claude-sonnet-4-5',
    content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', stop_sequence: null, usage,
  }), { status: 200, headers: { 'Content-Type': 'application/json' } })));
}

function stubStream(deltaUsage: unknown): void {
  vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true, status: 200, body: streamBody([
    chunkFrame({ type: 'message_start', message: { model: 'claude-sonnet-4-5', usage: { input_tokens: 100, output_tokens: 1 } } }),
    chunkFrame({ type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } }),
    chunkFrame({ type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } }),
    chunkFrame({ type: 'content_block_stop', index: 0 }),
    chunkFrame({ type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: deltaUsage }),
    chunkFrame({ type: 'message_stop' }),
  ]) })));
}

describe('BedrockAdapter reads output_tokens_details.thinking_tokens', () => {
  it('on a whole response: a number is the count, zero is zero, absent stays absent, a string is no count', async () => {
    stubWhole({ input_tokens: 100, output_tokens: 60, output_tokens_details: { thinking_tokens: 40 } });
    expect((await adapter().complete(request)).usage).toMatchObject({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    stubWhole({ input_tokens: 100, output_tokens: 60, output_tokens_details: { thinking_tokens: 0 } });
    expect((await adapter().complete(request)).usage.thinkingTokens).toBe(0);
    stubWhole({ input_tokens: 100, output_tokens: 60 });
    expect('thinkingTokens' in (await adapter().complete(request)).usage).toBe(false);
    stubWhole({ input_tokens: 100, output_tokens: 60, output_tokens_details: { thinking_tokens: '40' } });
    expect('thinkingTokens' in (await adapter().complete(request)).usage).toBe(false);
  });

  it('in message_delta: the same, and the synthetic final message carries the field', async () => {
    stubStream({ output_tokens: 60, output_tokens_details: { thinking_tokens: 40 } });
    const reported = await adapter().stream(request, { onChunk: () => {} } as any);
    expect(reported.usage).toMatchObject({ inputTokens: 100, outputTokens: 60, thinkingTokens: 40 });
    expect((reported.raw as { usage: { output_tokens_details?: unknown } }).usage.output_tokens_details).toEqual({ thinking_tokens: 40 });
    stubStream({ output_tokens: 60, output_tokens_details: { thinking_tokens: 0 } });
    expect((await adapter().stream(request, { onChunk: () => {} } as any)).usage.thinkingTokens).toBe(0);
    stubStream({ output_tokens: 60 });
    const absent = await adapter().stream(request, { onChunk: () => {} } as any);
    expect('thinkingTokens' in absent.usage).toBe(false);
    expect('output_tokens_details' in (absent.raw as { usage: object }).usage).toBe(false);
    stubStream({ output_tokens: 60, output_tokens_details: { thinking_tokens: '40' } });
    expect('thinkingTokens' in (await adapter().stream(request, { onChunk: () => {} } as any)).usage).toBe(false);
  });
});
