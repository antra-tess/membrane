/**
 * OpenAI-compatible Chat Completions: a role:'tool' message carries text, and
 * the Chat Completions schema has no image part for it. Tool-result images are
 * lifted onto a user message right after the tool messages, so the model
 * actually receives the image. Before this, JSON.stringify put the inline
 * base64 into the tool message and no image_url part was ever sent.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { OpenAICompatibleAdapter, toOpenAIMessages } from '../../src/providers/openai-compatible.js';
import {
  TOOL_RESULT_IMAGES_USER_NOTE,
  TOOL_RESULT_IMAGE_FOLLOWS_PLACEHOLDER,
  splitToolResultContent,
} from '../../src/providers/utils.js';
import type { ContentBlock } from '../../src/types/index.js';

const PNG_HEADER = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ';
const PNG = PNG_HEADER + 'A'.repeat(40);
const NOT_IMAGE = Buffer.from('not an image').toString('base64');

const imageBlock = (data = PNG): ContentBlock => ({
  type: 'image', source: { type: 'base64', data, mediaType: 'image/png' },
});

const chatCompletion = () => new Response(JSON.stringify({
  id: 'chatcmpl-test', object: 'chat.completion', created: 0, model: 'test-model',
  choices: [{ index: 0, message: { role: 'assistant', content: 'I see it.' }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
}), { headers: { 'content-type': 'application/json' } });

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

interface WireMessage { role: string; content?: unknown; tool_call_id?: string }

const adapter = () => new OpenAICompatibleAdapter({ apiKey: 'test-key', baseURL: 'http://localhost:9999/v1' });

async function sentMessages(messages: unknown[]): Promise<WireMessage[]> {
  const fetchMock = vi.fn().mockImplementation(async () => chatCompletion());
  vi.stubGlobal('fetch', fetchMock);
  await adapter().complete({ model: 'local-model', maxTokens: 32, messages });
  expect(fetchMock).toHaveBeenCalledTimes(1);
  const body = JSON.parse(fetchMock.mock.calls[0]![1].body as string) as { messages: WireMessage[] };
  return body.messages;
}

function toolResultMessage(results: ContentBlock[]): unknown {
  return {
    role: 'user',
    content: [{ type: 'tool_result', tool_use_id: 'shot_1', content: results }],
  };
}

describe('splitToolResultContent', () => {
  it('lifts a base64 image out of the tool text and leaves a note in its place', () => {
    const split = splitToolResultContent([
      { type: 'text', text: 'Screenshot taken' },
      imageBlock(),
    ]);
    expect(split.images).toEqual([
      { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG}` } },
    ]);
    expect(split.text).not.toContain(PNG);
    expect(JSON.parse(split.text)).toEqual([
      { type: 'text', text: 'Screenshot taken' },
      { type: 'text', text: TOOL_RESULT_IMAGE_FOLLOWS_PLACEHOLDER },
    ]);
  });

  it('honours media_type and mediaType on the image source', () => {
    const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46]).toString('base64');
    const fromSnake = splitToolResultContent([
      { type: 'image', source: { type: 'base64', data: jpeg, media_type: 'image/jpeg' } },
    ]);
    const fromCamel = splitToolResultContent([
      { type: 'image', source: { type: 'base64', data: jpeg, mediaType: 'image/jpeg' } },
    ]);
    expect(fromSnake.images).toEqual([{ type: 'image_url', image_url: { url: `data:image/jpeg;base64,${jpeg}` } }]);
    expect(fromCamel.images).toEqual(fromSnake.images);
  });

  it('leaves image-free arrays byte-identical to JSON.stringify', () => {
    const content = [{ type: 'text', text: 'one' }, { type: 'text', text: 'two' }];
    const split = splitToolResultContent(content);
    expect(split.text).toBe(JSON.stringify(content));
    expect(split.images).toEqual([]);
  });

  it('passes string content through with no images', () => {
    expect(splitToolResultContent('plain result')).toEqual({ text: 'plain result', images: [] });
  });

  it('keeps a placeholder for an image it cannot encode and does not lift it', () => {
    const split = splitToolResultContent([
      { type: 'text', text: 'Screenshot taken' },
      { type: 'image', source: { type: 'base64', data: NOT_IMAGE, mediaType: 'image/png' } },
    ]);
    expect(split.images).toEqual([]);
    const blocks = JSON.parse(split.text) as Array<{ type: string; text?: string }>;
    expect(blocks[0]).toEqual({ type: 'text', text: 'Screenshot taken' });
    expect(blocks[1]!.type).toBe('text');
    expect(blocks[1]!.text).toContain('NOT shown to you');
    expect(split.text).not.toContain(NOT_IMAGE);
  });
});

describe('OpenAICompatibleAdapter: tool-result images', () => {
  it('sends the image as an image_url part on a user message after the tool message', async () => {
    const messages = await sentMessages([
      { role: 'assistant', content: [{ type: 'tool_use', id: 'shot_1', name: 'shot', input: {} }] },
      toolResultMessage([{ type: 'text', text: 'Screenshot taken' }, imageBlock()]),
    ]);
    const toolIdx = messages.findIndex(m => m.role === 'tool');
    expect(toolIdx).toBeGreaterThanOrEqual(0);
    expect(messages[toolIdx]!.content).toContain('Screenshot taken');
    expect(messages[toolIdx]!.content).not.toContain(PNG);
    expect(messages[toolIdx + 1]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: TOOL_RESULT_IMAGES_USER_NOTE },
        { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG}` } },
      ],
    });
  });

  it('sends no image part when the image cannot be encoded — just the placeholder', async () => {
    const messages = await sentMessages([
      { role: 'assistant', content: [{ type: 'tool_use', id: 'shot_1', name: 'shot', input: {} }] },
      toolResultMessage([
        { type: 'text', text: 'Screenshot taken' },
        { type: 'image', source: { type: 'base64', data: NOT_IMAGE, mediaType: 'image/png' } },
      ]),
    ]);
    const serialized = JSON.stringify(messages);
    expect(serialized).toContain('NOT shown to you');
    expect(serialized).not.toContain('image_url');
    expect(serialized).not.toContain(NOT_IMAGE);
  });

  it('keeps image-free tool results exactly as JSON.stringify produced them and adds no user message', async () => {
    const results: ContentBlock[] = [{ type: 'text', text: 'line one' }, { type: 'text', text: 'line two' }];
    const messages = await sentMessages([
      { role: 'assistant', content: [{ type: 'tool_use', id: 'shot_1', name: 'shot', input: {} }] },
      toolResultMessage(results),
    ]);
    const tool = messages.find(m => m.role === 'tool')!;
    expect(tool.content).toBe(JSON.stringify(results));
    const idx = messages.indexOf(tool);
    expect(messages.slice(idx + 1).some(m => JSON.stringify(m).includes(TOOL_RESULT_IMAGES_USER_NOTE))).toBe(false);
  });

  it('collects images from several tool results into one user message after all tool messages', async () => {
    const messages = await sentMessages([
      {
        role: 'assistant',
        content: [
          { type: 'tool_use', id: 'shot_1', name: 'shot', input: {} },
          { type: 'tool_use', id: 'shot_2', name: 'shot', input: {} },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'shot_1', content: [{ type: 'text', text: 'first' }, imageBlock()] },
          { type: 'tool_result', tool_use_id: 'shot_2', content: [{ type: 'text', text: 'second' }, imageBlock()] },
        ],
      },
    ]);
    const toolIdxs = messages.map((m, i) => (m.role === 'tool' ? i : -1)).filter(i => i >= 0);
    expect(toolIdxs).toHaveLength(2);
    const imageMsg = messages[toolIdxs[1]! + 1]!;
    expect(imageMsg.role).toBe('user');
    expect(imageMsg.content).toEqual([
      { type: 'text', text: TOOL_RESULT_IMAGES_USER_NOTE },
      { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG}` } },
      { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG}` } },
    ]);
  });
});

describe('toOpenAIMessages exported converter', () => {
  it('lifts tool-result images onto a user message after the tool message', () => {
    const out = toOpenAIMessages([
      {
        role: 'user',
        content: [
          { type: 'tool_result', toolUseId: 'shot_1', content: [{ type: 'text', text: 'Screenshot' }, imageBlock()] },
        ] as ContentBlock[],
      },
    ]);
    expect(out).toEqual([
      {
        role: 'tool',
        tool_call_id: 'shot_1',
        content: JSON.stringify([
          { type: 'text', text: 'Screenshot' },
          { type: 'text', text: TOOL_RESULT_IMAGE_FOLLOWS_PLACEHOLDER },
        ]),
      },
      {
        role: 'user',
        content: [
          { type: 'text', text: TOOL_RESULT_IMAGES_USER_NOTE },
          { type: 'image_url', image_url: { url: `data:image/png;base64,${PNG}` } },
        ],
      },
    ]);
  });
});

describe('toolResultImages: text-only opt-out', () => {
  it('keeps the placeholder and sends no image_url part', async () => {
    const fetchMock = vi.fn().mockImplementation(async () => chatCompletion());
    vi.stubGlobal('fetch', fetchMock);
    await new OpenAICompatibleAdapter({
      apiKey: 'test-key', baseURL: 'http://localhost:9999/v1', toolResultImages: 'text-only',
    }).complete({
      model: 'local-model', maxTokens: 32,
      messages: [
        { role: 'assistant', content: [{ type: 'tool_use', id: 'shot_1', name: 'shot', input: {} }] },
        toolResultMessage([{ type: 'text', text: 'Screenshot taken' }, imageBlock()]),
      ],
    });
    const body = fetchMock.mock.calls[0]![1].body as string;
    expect(body).not.toContain('image_url');
    expect(body).not.toContain(PNG);
    expect(body).toContain('tool results reach this model as text only');
  });

  it('toOpenAIMessages(..., "text-only") keeps the placeholder', () => {
    const out = toOpenAIMessages([
      {
        role: 'user',
        content: [{ type: 'tool_result', toolUseId: 'shot_1', content: [{ type: 'text', text: 'Screenshot' }, imageBlock()] }] as ContentBlock[],
      },
    ], 'text-only');
    const serialized = JSON.stringify(out);
    expect(serialized).not.toContain('image_url');
    expect(serialized).not.toContain(PNG);
    expect(serialized).toContain('tool results reach this model as text only');
  });
});
