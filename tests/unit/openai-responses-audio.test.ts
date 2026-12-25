import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import { normalizeResponsesInput } from '../../src/providers/responses-input.js';
import { Membrane } from '../../src/membrane.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import { capLiveAudio, withoutResponsesAudio } from '../../src/utils/audio-media.js';
import { responsesModelTakesAudio } from '../../src/registry/model-capabilities.js';
import type { ContentBlock } from '../../src/types/index.js';
import { FidelityNotes } from '../../src/utils/fidelity.js';

const options = { participantMode: 'multiuser' as const, assistantParticipant: 'Astra' };
const clip = (bytes: number) => Buffer.alloc(bytes, 7).toString('base64');
const audio = (data: string, mediaType = 'audio/ogg') =>
  ({ type: 'audio', source: { type: 'base64', data, mediaType } }) as ContentBlock;
type Part = { type: string; text?: string; audio_url?: string };
const partsOf = (items: unknown[]): Part[] =>
  (items as Array<{ content?: unknown }>).flatMap((i) => (Array.isArray(i.content) ? i.content as Part[] : []));
const build = (messages: Parameters<OpenAIResponsesFormatter['buildMessages']>[0]) =>
  new OpenAIResponsesFormatter().buildMessages(messages, options).messages as unknown[];

const ENV_KEYS = ['MEMBRANE_AUDIO_MAX_LIVE', 'MEMBRANE_AUDIO_MAX_LIVE_BYTES', 'MEMBRANE_MAX_REQUEST_BYTES'] as const;
const savedEnv = Object.fromEntries(ENV_KEYS.map((k) => [k, process.env[k]]));

afterEach(() => {
  for (const k of ENV_KEYS) {
    if (savedEnv[k] === undefined) delete process.env[k];
    else process.env[k] = savedEnv[k];
  }
  vi.unstubAllGlobals();
});

describe('Responses audio input', () => {
  describe('OpenAIResponsesFormatter', () => {
    it('sends a user audio block as input_audio, a data URL of its canonical type', () => {
      const parts = partsOf(build([
        { participant: 'Helen', content: [audio(clip(100), 'audio/mp3'), { type: 'text', text: 'listen' }] },
      ]));
      expect(parts[0]?.type).toBe('input_audio');
      expect(parts[0]?.audio_url).toBe(`data:audio/mpeg;base64,${clip(100)}`);
      expect(parts[1]).toEqual({ type: 'input_text', text: 'listen' });
    });

    it("takes MCP's form of an audio block ({ type, data, mimeType })", () => {
      const parts = partsOf(build([
        { participant: 'Helen', content: [{ type: 'audio', data: clip(50), mimeType: 'audio/ogg' } as unknown as ContentBlock] },
      ]));
      expect(parts[0]?.type).toBe('input_audio');
    });

    it("doesn't send the assistant's own audio as audio", () => {
      const items = build([{ participant: 'Astra', content: [audio(clip(50)), { type: 'text', text: 'hi' }] }]);
      expect(JSON.stringify(items)).not.toContain('input_audio');
    });

    it('puts a note in place of a format the API does not take, and reports the alteration', () => {
      const fidelity = new FidelityNotes();
      const items = new OpenAIResponsesFormatter().buildMessages(
        [{ participant: 'Helen', content: [audio(clip(50), 'audio/flac')] }],
        { ...options, fidelity },
      ).messages as unknown[];
      const parts = partsOf(items);
      expect(parts[0]?.type).toBe('input_text');
      expect(parts[0]?.text).toContain('audio/flac');
      expect([...fidelity.altered]).toEqual([0]);
    });

    it('keeps only the newest clips attached (MEMBRANE_AUDIO_MAX_LIVE)', () => {
      process.env.MEMBRANE_AUDIO_MAX_LIVE = '1';
      const parts = partsOf(build([
        { participant: 'Helen', content: [audio(clip(100))] },
        { participant: 'Astra', content: [{ type: 'text', text: 'heard' }] },
        { participant: 'Helen', content: [audio(clip(100))] },
      ]));
      expect(parts.map((p) => p.type)).toEqual(['input_text', 'output_text', 'input_audio']);
      expect(parts[0]?.text).toMatch(/earlier turn/);
    });

    it("keeps the request under membrane's byte cap, so a long clip can't make every request refuse", () => {
      process.env.MEMBRANE_MAX_REQUEST_BYTES = String(400 * 1024);
      const big = partsOf(build([{ participant: 'Helen', content: [audio(clip(600 * 1024))] }]));
      expect(big[0]?.type).toBe('input_text');
      expect(big[0]?.text).toMatch(/size cap/);
      const small = partsOf(build([{ participant: 'Helen', content: [audio(clip(50 * 1024))] }]));
      expect(small[0]?.type).toBe('input_audio');
    });
  });

  describe('normalizeResponsesInput (subscription mode)', () => {
    it('sends a membrane audio block as input_audio, not as built', () => {
      const parts = partsOf(normalizeResponsesInput(
        [{ role: 'user', content: [audio(clip(40)), { type: 'text', text: 'x' }] }] as never,
      ));
      expect(parts.map((p) => p.type)).toEqual(['input_audio', 'input_text']);
    });

    it('passes a native input_audio part through unchanged', () => {
      const native = [{ type: 'message', role: 'user', content: [{ type: 'input_audio', audio_url: 'data:audio/ogg;base64,AAAA' }] }];
      expect(normalizeResponsesInput(native as never)[0]).toBe(native[0]);
    });
  });

  describe('capLiveAudio and withoutResponsesAudio', () => {
    it('return the same array when nothing changes', () => {
      const native = [{ type: 'message', role: 'user', content: [{ type: 'input_audio', audio_url: 'data:audio/ogg;base64,AAAA' }] }];
      expect(capLiveAudio(native)).toBe(native);
      const textOnly = [{ type: 'message', role: 'user', content: [{ type: 'input_text', text: 'hi' }] }];
      expect(withoutResponsesAudio(textOnly, 'gpt-6.1-sol')).toBe(textOnly);
    });
  });

  describe('responsesModelTakesAudio', () => {
    it('names gpt-6.3-astra and its dated ids only', () => {
      expect(responsesModelTakesAudio('gpt-6.3-astra')).toBe(true);
      expect(responsesModelTakesAudio('gpt-6.3-astra-2026-12-11')).toBe(true);
      expect(responsesModelTakesAudio('openai/gpt-6.3-astra')).toBe(true);
      expect(responsesModelTakesAudio('gpt-6.2-astra')).toBe(false);
      expect(responsesModelTakesAudio('gpt-6.1-sol')).toBe(false);
      expect(responsesModelTakesAudio('gpt-6.3-astral')).toBe(false);
    });
  });

  describe('OpenAIResponsesAPIAdapter', () => {
    const okResponse = (model: string) => new Response(JSON.stringify({
      id: 'resp_1', model, status: 'completed',
      output: [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }],
      usage: { input_tokens: 5, output_tokens: 1, total_tokens: 6 },
    }), { status: 200, headers: { 'Content-Type': 'application/json' } });

    async function sentParts(model: string): Promise<Part[]> {
      const fetchMock = vi.fn().mockResolvedValue(okResponse(model));
      vi.stubGlobal('fetch', fetchMock);
      const membrane = new Membrane(
        new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' }),
        { formatter: new OpenAIResponsesFormatter(), assistantParticipant: 'Astra' },
      );
      await membrane.complete({
        messages: [{ participant: 'Helen', content: [audio(clip(64)), { type: 'text', text: 'listen' }] }],
        config: { model, maxTokens: 100 },
      });
      const body = JSON.parse(String((fetchMock.mock.calls[0]?.[1] as RequestInit).body));
      return partsOf(body.input);
    }

    it('sends input_audio to a model that takes audio', async () => {
      const parts = await sentParts('gpt-6.3-astra');
      expect(parts[0]?.type).toBe('input_audio');
    });

    it('sends a note in its place to a model that does not, so the request is not refused', async () => {
      const parts = await sentParts('gpt-6.1-sol');
      expect(parts[0]).toEqual({ type: 'input_text', text: '[audio clip (audio/ogg, ~64B): not sent: gpt-6.1-sol does not take audio]' });
      expect(parts[1]).toEqual({ type: 'input_text', text: 'listen' });
    });

    it("attributes the note it puts in a non-listening model's request to the message the clip came from", async () => {
      const completed = { id: 'r', model: 'gpt-6.1-sol', status: 'completed', output: [{ type: 'message', id: 'm', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 5, output_tokens: 1, total_tokens: 6 } };
      vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(
        `data: ${JSON.stringify({ type: 'response.output_text.delta', delta: 'ok' })}\n\ndata: ${JSON.stringify({ type: 'response.completed', response: completed })}\n\n`,
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      )));
      const membrane = new Membrane(
        new OpenAIResponsesAPIAdapter({ apiKey: 'sk-test' }),
        { formatter: new OpenAIResponsesFormatter(), assistantParticipant: 'Astra' },
      );
      const stream = membrane.streamYielding({
        messages: [
          { participant: 'Helen', content: [{ type: 'text', text: 'hello' }] },
          { participant: 'Helen', content: [audio(clip(64)), { type: 'text', text: 'listen' }] },
        ],
        config: { model: 'gpt-6.1-sol', maxTokens: 100 },
      });
      const rounds: Array<{ fidelity: string; altered: { messages: number[] } }> = [];
      for await (const event of stream) {
        if (event.type === 'usage' && event.round) rounds.push(event.round);
        if (event.type === 'error') throw event.error;
      }
      expect(rounds).toHaveLength(1);
      expect(rounds[0]!.fidelity).toBe('established');
      expect(rounds[0]!.altered.messages).toEqual([1]);
    });

    it('converts NativeFormatter audio on the subscription path too', async () => {
      const fetchMock = vi.fn().mockResolvedValue(new Response(
        'data: {"type":"response.completed","response":{"id":"r","model":"gpt-6.3-astra","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":0,"total_tokens":1}}}\n\n',
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
      ));
      vi.stubGlobal('fetch', fetchMock);
      const membrane = new Membrane(
        new OpenAIResponsesAPIAdapter({ mode: 'subscription', credentials: () => ({ token: 'tok' }) }),
        { formatter: new NativeFormatter(), assistantParticipant: 'Astra' },
      );
      await membrane.complete({
        messages: [{ participant: 'Helen', content: [audio(clip(64)), { type: 'text', text: 'listen' }] }],
        config: { model: 'gpt-6.3-astra', maxTokens: 100 },
      }).catch(() => undefined);
      const init = fetchMock.mock.calls[0]?.[1] as RequestInit | undefined;
      expect(init).toBeDefined();
      const parts = partsOf(JSON.parse(String(init!.body)).input);
      expect(parts.some((p) => p.type === 'input_audio')).toBe(true);
      expect(JSON.stringify(parts)).not.toContain('"type":"audio"');
    });
  });
});
