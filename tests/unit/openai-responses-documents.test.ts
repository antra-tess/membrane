import { afterEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { OpenAIResponsesFormatter } from '../../src/formatters/openai-responses.js';
import { OpenAIResponsesAPIAdapter } from '../../src/providers/openai-responses-api.js';
import type { NormalizedMessage, RoundReport } from '../../src/types/index.js';
import { FidelityNotes } from '../../src/utils/fidelity.js';

const PDF = Buffer.from('%PDF-1.4\n%%EOF\n').toString('base64');
const PDF_URL = `data:application/pdf;base64,${PDF}`;
const NOTE = '[Document: application/pdf, ~0KB, not shown to you]';
const text = (value: string) => ({ type: 'text', text: value });
const document = (data = PDF, mediaType = 'application/pdf', extra: object = {}) =>
  ({ type: 'document', source: { type: 'base64', data, mediaType }, ...extra });
const from = (participant: string, ...content: unknown[]) => ({ participant, content }) as NormalizedMessage;

function build(messages: NormalizedMessage[]) {
  const fidelity = new FidelityNotes();
  const items = new OpenAIResponsesFormatter()
    .buildMessages(messages, { participantMode: 'multiuser', assistantParticipant: 'Agent', fidelity }).messages as any[];
  return { items, parts: items.flatMap((item) => item.content ?? []), altered: [...fidelity.altered] };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe('a document in a user message, built by OpenAIResponsesFormatter', () => {
  it('a base64 PDF goes as input_file, in its place among the other parts', () => {
    const { items, altered } = build([from('User', text('read this'), document(PDF, 'application/pdf', { filename: 'plan.pdf' }), text('please'))]);
    expect(items).toEqual([{ type: 'message', role: 'user', content: [
      { type: 'input_text', text: 'read this' },
      { type: 'input_file', filename: 'plan.pdf', file_data: PDF_URL },
      { type: 'input_text', text: 'please' },
    ] }]);
    expect(altered).toEqual([]);
  });

  it.each([
    [undefined, 'document.pdf'],
    [' ', 'document.pdf'],
    ['Report', 'Report.pdf'],
    ['Report.PDF', 'Report.PDF'],
  ])('filename %j is sent as %s', (filename, sent) => {
    expect(build([from('User', document(PDF, 'application/pdf', { filename }))]).parts[0].filename).toBe(sent);
  });

  it("a PDF in MCP's form goes the same way", () => {
    expect(build([from('User', { type: 'document', data: PDF, mimeType: 'application/pdf' })]).parts)
      .toEqual([{ type: 'input_file', filename: 'document.pdf', file_data: PDF_URL }]);
  });

  it.each([
    ['another type', document(Buffer.alloc(3072).toString('base64'), 'application/zip'), '[Document: application/zip, ~3KB, not shown to you]'],
    ['a PDF label on data that is no PDF', document(Buffer.from('plain text').toString('base64')), NOTE],
    ['a PDF with no data', document(''), NOTE],
    ['a URL source', { type: 'document', source: { type: 'url', url: 'https://example.com/a.pdf' } }, '[Document: unknown, not shown to you]'],
    ['no source at all', { type: 'document' }, '[Document: unknown, not shown to you]'],
  ])('%s goes as a note, and its message is reported altered', (_name, block, note) => {
    const { parts, altered } = build([from('User', text('hi')), from('User', block)]);
    expect(parts[1]).toEqual({ type: 'input_text', text: note });
    expect(altered).toEqual([1]);
  });

  it("the assistant's own document is left out and reported, as its images are", () => {
    const { parts, altered } = build([from('Agent', text('here'), document())]);
    expect(parts).toEqual([{ type: 'output_text', text: 'here' }]);
    expect(altered).toEqual([0]);
  });

  it('over the request byte cap, the oldest PDFs become notes, and a native item stays as given', () => {
    vi.stubEnv('MEMBRANE_MAX_REQUEST_BYTES', '10000');
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const big = Buffer.concat([Buffer.from('%PDF-1.4\n'), Buffer.alloc(3000)]).toString('base64');
    const raw = { type: 'message', role: 'user', content: [{ type: 'input_file', filename: 'n.pdf', file_data: `data:application/pdf;base64,${big}` }] };
    const before = structuredClone(raw);
    const { items, parts, altered } = build([
      from('User', { ...text(''), rawItem: raw }),
      from('User', document(big)),
      from('User', document(big)),
    ]);
    expect(items[0]).toBe(raw);
    expect(raw).toEqual(before);
    expect(parts.map((part) => part.type)).toEqual(['input_file', 'input_text', 'input_file']);
    expect(parts[1].text).toBe('[Document: application/pdf, ~3KB, not shown to you]');
    expect(altered).toEqual([1]);
    expect(warn).toHaveBeenCalledTimes(1);
  });
});

describe('a document in a user message, through OpenAIResponsesAPIAdapter', () => {
  const adapterFor = (mode: 'api' | 'subscription') => new OpenAIResponsesAPIAdapter(
    mode === 'api' ? { apiKey: 'sk-test' } : { mode, credentials: async () => ({ token: 'test' }) },
  );

  function stubFetch(): any[] {
    const bodies: any[] = [];
    const response = {
      id: 'r', model: 'gpt-5.4', status: 'completed',
      output: [{ type: 'message', id: 'm', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }],
      usage: { input_tokens: 5, output_tokens: 1, total_tokens: 6 },
    };
    vi.stubGlobal('fetch', vi.fn(async (_url: unknown, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return new Response(`data: ${JSON.stringify({ type: 'response.completed', response })}\n\n`, { headers: { 'content-type': 'text/event-stream' } });
    }));
    return bodies;
  }

  it.each([
    ['api', { type: 'input_file', filename: 'plan.pdf', file_data: PDF_URL }, []],
    ['subscription', { type: 'input_text', text: NOTE }, [1]],
  ] as const)('%s mode sends the right part, and the round report says what was altered', async (mode, part, altered) => {
    const bodies = stubFetch();
    const membrane = new Membrane(adapterFor(mode), { formatter: new OpenAIResponsesFormatter(), assistantParticipant: 'Agent' });
    const rounds: RoundReport[] = [];
    const stream = membrane.streamYielding({
      messages: [from('User', text('hi')), from('User', text('read'), document(PDF, 'application/pdf', { filename: 'plan.pdf' }))],
      config: { model: 'gpt-5.4', maxTokens: 64 },
    });
    for await (const event of stream) {
      if (event.type === 'usage' && event.round) rounds.push(event.round);
      if (event.type === 'error') throw event.error;
    }
    expect(bodies[0].input[1].content).toEqual([{ type: 'input_text', text: 'read' }, part]);
    expect(rounds).toHaveLength(1);
    expect(rounds[0]).toMatchObject({ fidelity: 'established', altered: { messages: altered } });
  });

  it('subscription mode, called directly: a document block and an inline native PDF go as notes, a file_id as given', async () => {
    const bodies = stubFetch();
    const block = document();
    const inline = { type: 'input_file', filename: 'a.pdf', file_data: PDF_URL.replace('pdf', 'PDF') };
    const stored = { type: 'input_file', file_id: 'file_1' };
    const own = document();
    const heard: unknown[] = [];
    await adapterFor('subscription').complete({
      model: 'gpt-5.4', maxTokens: 64,
      messages: [
        { role: 'user', content: [block] },
        { type: 'message', role: 'user', content: [inline, stored] },
        { role: 'assistant', content: [own, text('done')] },
      ],
    } as any, { onContentAltered: (altered) => heard.push(altered) });
    expect(bodies[0].input.map((item: any) => item.content)).toEqual([
      [{ type: 'input_text', text: NOTE }],
      [{ type: 'input_text', text: NOTE }, stored],
      [{ type: 'output_text', text: 'done' }],
    ]);
    expect(new Set(heard)).toEqual(new Set([block, own, inline]));
    expect(heard).toHaveLength(3);
  });
});
