/**
 * OpenAI-compatible Chat Completions: a role:'tool' message carries text, and
 * the Chat Completions schema has no image part for it. With
 * `toolResultImages: 'native'`, tool-result images are lifted onto ONE user
 * message after the run of tool messages (the default is 'text-only': the
 * constant placeholder stays in the tool message and no image part is sent).
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Membrane } from '../../src/membrane.js';
import { NativeFormatter } from '../../src/formatters/native.js';
import { OpenAICompatibleAdapter, toOpenAIMessages } from '../../src/providers/openai-compatible.js';
import {
  TEXT_ONLY_TOOL_RESULT_IMAGE_PLACEHOLDER,
  TOOL_RESULT_IMAGE_UNSUPPORTED_PLACEHOLDER,
  splitToolResultContents,
  toolResultImageAttachedText,
  toolResultImageLabel,
} from '../../src/providers/utils.js';
import type { ContentBlock, NormalizedMessage } from '../../src/types/index.js';

const PNG_HEADER = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ';
const PNG = PNG_HEADER + 'A'.repeat(40);
const JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46]).toString('base64');
const NOT_IMAGE = Buffer.from('not an image').toString('base64');
const PNG_DATA_URL = `data:image/png;base64,${PNG}`;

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

interface WireMessage { role: string; content?: unknown; tool_call_id?: string; tool_calls?: unknown }

const adapter = (toolResultImages?: 'native' | 'text-only') =>
  new OpenAICompatibleAdapter({
    apiKey: 'test-key', baseURL: 'http://localhost:9999/v1',
    ...(toolResultImages ? { toolResultImages } : {}),
  });
const nativeAdapter = () => adapter('native');

async function sentMessages(messages: unknown[], withAdapter = nativeAdapter()): Promise<WireMessage[]> {
  const fetchMock = vi.fn().mockImplementation(async () => chatCompletion());
  vi.stubGlobal('fetch', fetchMock);
  await withAdapter.complete({ model: 'local-model', maxTokens: 32, messages });
  expect(fetchMock).toHaveBeenCalledTimes(1);
  const body = JSON.parse(fetchMock.mock.calls[0]![1].body as string) as { messages: WireMessage[] };
  return body.messages;
}

function assistantCalls(...ids: string[]): unknown {
  return {
    role: 'assistant',
    content: ids.map((id) => ({ type: 'tool_use', id, name: 'shot', input: {} })),
  };
}

function toolResultMessage(id: string, results: ContentBlock[], extra: ContentBlock[] = []): unknown {
  return {
    role: 'user',
    content: [{ type: 'tool_result', tool_use_id: id, content: results }, ...extra],
  };
}

function normalizedHistory(resultContent: ContentBlock[]): NormalizedMessage[] {
  return [
    { participant: 'User', content: [{ type: 'text', text: 'Take a screenshot' }] },
    { participant: 'Claude', content: [{ type: 'tool_use', id: 'shot_1', name: 'shot', input: {} }] },
    { participant: 'User', content: [{ type: 'tool_result', toolUseId: 'shot_1', content: resultContent }] },
    { participant: 'User', content: [{ type: 'text', text: 'What do you see?' }] },
  ];
}

async function membraneBody(resultContent: ContentBlock[]): Promise<{ messages: WireMessage[] }> {
  const fetchMock = vi.fn().mockImplementation(async () => chatCompletion());
  vi.stubGlobal('fetch', fetchMock);
  await new Membrane(nativeAdapter(), { formatter: new NativeFormatter() }).complete({
    messages: normalizedHistory(resultContent),
    assistantParticipant: 'Claude',
    config: { model: 'local-model', maxTokens: 32 },
  });
  expect(fetchMock).toHaveBeenCalledTimes(1);
  return JSON.parse(fetchMock.mock.calls[0]![1].body as string) as { messages: WireMessage[] };
}

describe('splitToolResultContents', () => {
  it('lifts a base64 image out of the tool text and leaves an indexed attachment text', () => {
    const { texts, images } = splitToolResultContents([
      { toolCallId: 'shot_1', content: [{ type: 'text', text: 'Screenshot taken' }, imageBlock()] },
    ]);
    expect(images).toEqual([
      {
        index: 1,
        toolCallId: 'shot_1',
        label: toolResultImageLabel(1, 1, 'shot_1'),
        part: { type: 'image_url', image_url: { url: PNG_DATA_URL } },
      },
    ]);
    expect(images[0]!.label).toBe('[image 1 of 1, from tool call shot_1]');
    expect(JSON.parse(texts[0]!)).toEqual([
      { type: 'text', text: 'Screenshot taken' },
      { type: 'text', text: toolResultImageAttachedText(1, 1) },
    ]);
    expect(toolResultImageAttachedText(1, 1)).toContain('image 1 of 1');
    expect(texts[0]).not.toContain(PNG);
  });

  it('honours media_type and mediaType on the image source', () => {
    const fromSnake = splitToolResultContents([
      { toolCallId: 'shot_1', content: [{ type: 'image', source: { type: 'base64', data: JPEG, media_type: 'image/jpeg' } }] },
    ]);
    const fromCamel = splitToolResultContents([
      { toolCallId: 'shot_1', content: [{ type: 'image', source: { type: 'base64', data: JPEG, mediaType: 'image/jpeg' } }] },
    ]);
    expect(fromSnake.images[0]!.part).toEqual({
      type: 'image_url', image_url: { url: `data:image/jpeg;base64,${JPEG}` },
    });
    expect(fromCamel.images).toEqual(fromSnake.images);
  });

  it('numbers images across the whole run and names the tool call each came from', () => {
    const { texts, images } = splitToolResultContents([
      { toolCallId: 'shot_1', content: [imageBlock(), { type: 'text', text: 'first' }] },
      { toolCallId: 'shot_2', content: [{ type: 'text', text: 'second' }, imageBlock()] },
    ]);
    expect(images.map((image) => [image.index, image.label])).toEqual([
      [1, '[image 1 of 2, from tool call shot_1]'],
      [2, '[image 2 of 2, from tool call shot_2]'],
    ]);
    expect(JSON.parse(texts[0]!)).toEqual([
      { type: 'text', text: toolResultImageAttachedText(1, 2) },
      { type: 'text', text: 'first' },
    ]);
    expect(JSON.parse(texts[1]!)).toEqual([
      { type: 'text', text: 'second' },
      { type: 'text', text: toolResultImageAttachedText(2, 2) },
    ]);
  });

  it('leaves image-free arrays byte-identical to JSON.stringify', () => {
    const content = [{ type: 'text', text: 'one' }, { type: 'text', text: 'two' }];
    const { texts, images } = splitToolResultContents([{ toolCallId: 'shot_1', content }]);
    expect(texts[0]).toBe(JSON.stringify(content));
    expect(images).toEqual([]);
  });

  it('passes string and non-array content through with no images', () => {
    const { texts, images } = splitToolResultContents([
      { toolCallId: 'a', content: 'plain result' },
      { toolCallId: 'b', content: { ok: true } },
    ]);
    expect(texts).toEqual(['plain result', '{"ok":true}']);
    expect(images).toEqual([]);
  });

  it('lifts https and data: URL-source images and leaves no payload in the tool text', () => {
    const https = splitToolResultContents([
      { toolCallId: 'shot_1', content: [{ type: 'image', source: { type: 'url', url: 'https://example.com/cat.png' } }] },
    ]);
    expect(https.images[0]!.part).toEqual({
      type: 'image_url', image_url: { url: 'https://example.com/cat.png' },
    });

    const inline = splitToolResultContents([
      { toolCallId: 'shot_1', content: [{ type: 'text', text: 'shot' }, { type: 'image', source: { type: 'url', url: PNG_DATA_URL } }] },
    ]);
    expect(inline.images[0]!.part).toEqual({ type: 'image_url', image_url: { url: PNG_DATA_URL } });
    expect(inline.texts[0]).not.toContain(PNG);
    expect(JSON.parse(inline.texts[0]!)[1]).toEqual({ type: 'text', text: toolResultImageAttachedText(1, 1) });
  });

  it('lifts generated_image and MCP-shaped images', () => {
    const { texts, images } = splitToolResultContents([
      {
        toolCallId: 'shot_1',
        content: [
          { type: 'generated_image', data: PNG, mimeType: 'image/png' },
          { type: 'image', data: PNG, mimeType: 'image/png' },
        ],
      },
    ]);
    expect(images.map((image) => image.part.image_url.url)).toEqual([PNG_DATA_URL, PNG_DATA_URL]);
    expect(texts[0]).not.toContain(PNG);
  });

  it('keeps a specific placeholder for an image it cannot encode and does not lift it', () => {
    const { texts, images } = splitToolResultContents([
      { toolCallId: 'shot_1', content: [{ type: 'text', text: 'Screenshot taken' }, { type: 'image', source: { type: 'base64', data: NOT_IMAGE, mediaType: 'image/png' } }] },
    ]);
    expect(images).toEqual([]);
    const blocks = JSON.parse(texts[0]!) as Array<{ type: string; text?: string }>;
    expect(blocks[0]).toEqual({ type: 'text', text: 'Screenshot taken' });
    expect(blocks[1]!.type).toBe('text');
    expect(blocks[1]!.text).toContain('NOT shown to you');
    expect(blocks[1]!.text).not.toBe(TEXT_ONLY_TOOL_RESULT_IMAGE_PLACEHOLDER);
    expect(texts[0]).not.toContain(NOT_IMAGE);
  });

  it('uses the native unsupported placeholder (not the text-only one) for an image block it cannot read', () => {
    const { texts, images } = splitToolResultContents([
      { toolCallId: 'shot_1', content: [{ type: 'image', source: { data: PNG } }] },
    ]);
    expect(images).toEqual([]);
    expect(JSON.parse(texts[0]!)).toEqual([{ type: 'text', text: TOOL_RESULT_IMAGE_UNSUPPORTED_PLACEHOLDER }]);
    expect(texts[0]).not.toContain('tool results reach this model as text only');
    expect(texts[0]).not.toContain(PNG);
  });
});

describe('OpenAICompatibleAdapter default is text-only', () => {
  it('keeps the placeholder and sends no image_url part unless native is opted in', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      toolResultMessage('shot_1', [{ type: 'text', text: 'Screenshot taken' }, imageBlock()]),
    ], adapter());
    const serialized = JSON.stringify(messages);
    expect(serialized).not.toContain('image_url');
    expect(serialized).not.toContain(PNG);
    expect(serialized).toContain('tool results reach this model as text only');
    expect(serialized).toContain(TEXT_ONLY_TOOL_RESULT_IMAGE_PLACEHOLDER);
  });

  it('an explicit text-only option does the same', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      toolResultMessage('shot_1', [imageBlock()]),
    ], adapter('text-only'));
    expect(JSON.stringify(messages)).not.toContain('image_url');
  });
});


describe('OpenAICompatibleAdapter: tool-result images (native)', () => {
  it('sends the labelled image as a user message after the tool message', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      toolResultMessage('shot_1', [{ type: 'text', text: 'Screenshot taken' }, imageBlock()]),
    ]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool', 'user']);
    const tool = messages[1]!;
    expect(tool.tool_call_id).toBe('shot_1');
    expect(tool.content).toContain('Screenshot taken');
    expect(tool.content).not.toContain(PNG);
    expect(JSON.parse(tool.content as string)).toEqual([
      { type: 'text', text: 'Screenshot taken' },
      { type: 'text', text: toolResultImageAttachedText(1, 1) },
    ]);
    expect(messages[2]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
      ],
    });
  });

  it('sends no image part when the image cannot be encoded — the specific placeholder instead', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      toolResultMessage('shot_1', [
        { type: 'text', text: 'Screenshot taken' },
        { type: 'image', source: { type: 'base64', data: NOT_IMAGE, mediaType: 'image/png' } },
      ]),
    ]);
    const serialized = JSON.stringify(messages);
    expect(serialized).not.toContain('image_url');
    expect(serialized).not.toContain(NOT_IMAGE);
    expect(serialized).toContain('NOT shown to you');
    expect(serialized).not.toContain('tool results reach this model as text only');
  });

  it('keeps image-free tool results byte-identical and adds no user message', async () => {
    const results: ContentBlock[] = [{ type: 'text', text: 'line one' }, { type: 'text', text: 'line two' }];
    const messages = await sentMessages([assistantCalls('shot_1'), toolResultMessage('shot_1', results)]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool']);
    expect(messages[1]!.content).toBe(JSON.stringify(results));
  });

  it('labels images from several tool results in one message with their index and tool call', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1', 'shot_2'),
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'shot_1', content: [{ type: 'text', text: 'first' }, imageBlock()] },
          { type: 'tool_result', tool_use_id: 'shot_2', content: [{ type: 'text', text: 'second' }, imageBlock()] },
        ],
      },
    ]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool', 'tool', 'user']);
    expect(messages[1]!.tool_call_id).toBe('shot_1');
    expect(messages[2]!.tool_call_id).toBe('shot_2');
    expect(messages[3]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: '[image 1 of 2, from tool call shot_1]' },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        { type: 'text', text: '[image 2 of 2, from tool call shot_2]' },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
      ],
    });
  });

  it('keeps parallel tool results split across two messages together after both tool messages', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1', 'shot_2'),
      toolResultMessage('shot_1', [imageBlock()]),
      toolResultMessage('shot_2', [imageBlock()]),
    ]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool', 'tool', 'user']);
    expect(messages[1]!.tool_call_id).toBe('shot_1');
    expect(messages[2]!.tool_call_id).toBe('shot_2');
    expect(messages[3]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: '[image 1 of 2, from tool call shot_1]' },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        { type: 'text', text: '[image 2 of 2, from tool call shot_2]' },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
      ],
    });
  });

  it('folds a follow-up user message in the same tool turn into the one user message, images before the text', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      toolResultMessage('shot_1', [{ type: 'text', text: 'Screenshot taken' }, imageBlock()], [
        { type: 'text', text: 'What do you see?' },
      ]),
    ]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool', 'user']);
    expect(messages[2]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        { type: 'text', text: 'What do you see?' },
      ],
    });
    expect(messages[1]!.content).toContain('Screenshot taken');
  });

  it('folds a separate follow-up user message after the tool result into the same user message', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      toolResultMessage('shot_1', [imageBlock()]),
      { role: 'user', content: [{ type: 'text', text: 'What do you see?' }] },
    ]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool', 'user']);
    expect(messages[2]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        { type: 'text', text: 'What do you see?' },
      ],
    });
  });

  it.each([
    ['https URL', 'https://example.com/cat.png', 'https://example.com/cat.png'],
    ['data: URL', PNG_DATA_URL, PNG_DATA_URL],
  ])('lifts a %s-source image', async (_name, url, expected) => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      toolResultMessage('shot_1', [{ type: 'text', text: 'shot' }, { type: 'image', source: { type: 'url', url } }]),
    ]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool', 'user']);
    expect(messages[2]!.content).toEqual([
      { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
      { type: 'image_url', image_url: { url: expected } },
    ]);
    if (url.startsWith('data:')) expect(messages[1]!.content).not.toContain(PNG);
  });

  it('lifts generated_image and MCP-shaped images', async () => {
    const messages = await sentMessages([
      assistantCalls('shot_1'),
      {
        role: 'user',
        content: [{
          type: 'tool_result',
          tool_use_id: 'shot_1',
          content: [
            { type: 'generated_image', data: PNG, mimeType: 'image/png' },
            { type: 'image', data: PNG, mimeType: 'image/png' },
          ],
        }],
      },
    ]);
    expect(messages.map((m) => m.role)).toEqual(['assistant', 'tool', 'user']);
    expect((messages[2]!.content as Array<{ type: string; image_url?: { url: string } }>).filter((p) => p.type === 'image_url').map((p) => p.image_url!.url))
      .toEqual([PNG_DATA_URL, PNG_DATA_URL]);
    expect(messages[1]!.content).not.toContain(PNG);
  });
});

describe('Membrane.complete + NativeFormatter (native mode)', () => {
  it('keeps one user message after the tool message: images first, then the follow-up text', async () => {
    const body = await membraneBody([{ type: 'text', text: 'Screenshot taken' }, imageBlock()]);
    expect(body.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'user']);
    const tool = body.messages[2]!;
    expect(tool.content).toContain('Screenshot taken');
    expect(tool.content).not.toContain(PNG);
    expect(tool.content).toContain(toolResultImageAttachedText(1, 1));
    expect(body.messages[3]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        { type: 'text', text: 'User: What do you see?' },
      ],
    });
  });

  it.each([
    ['https URL', 'https://example.com/cat.png', 'https://example.com/cat.png'],
    ['data: URL', PNG_DATA_URL, PNG_DATA_URL],
  ])('lifts a %s-source image', async (_name, url, expected) => {
    const body = await membraneBody([{ type: 'text', text: 'shot' }, { type: 'image', source: { type: 'url', url } }]);
    expect(body.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'user']);
    expect(body.messages[3]!.content).toEqual([
      { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
      { type: 'image_url', image_url: { url: expected } },
      { type: 'text', text: 'User: What do you see?' },
    ]);
    if (url.startsWith('data:')) expect(body.messages[2]!.content).not.toContain(PNG);
  });

  it('keeps the specific placeholder for an image it cannot encode and sends no image_url part', async () => {
    const body = await membraneBody([
      { type: 'text', text: 'Screenshot taken' },
      { type: 'image', source: { type: 'base64', data: NOT_IMAGE, mediaType: 'image/png' } },
    ]);
    const serialized = JSON.stringify(body);
    expect(serialized).not.toContain('image_url');
    expect(serialized).not.toContain(NOT_IMAGE);
    expect(serialized).toContain('NOT shown to you');
    expect(body.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'user']);
  });
});

describe('toOpenAIMessages exported converter', () => {
  const toolResultBlock = (id: string, results: ContentBlock[], extra: ContentBlock[] = []): ContentBlock =>
    [{ type: 'tool_result', toolUseId: id, content: results } as ContentBlock, ...extra];
  const callBlock = (id: string): ContentBlock =>
    ({ type: 'tool_use', id, name: 'shot', input: {} } as ContentBlock);

  it('defaults to text-only and sends no image_url part', () => {
    const out = toOpenAIMessages([
      { role: 'user', content: toolResultBlock('shot_1', [{ type: 'text', text: 'Screenshot' }, imageBlock()]) },
    ]);
    const serialized = JSON.stringify(out);
    expect(serialized).not.toContain('image_url');
    expect(serialized).not.toContain(PNG);
    expect(serialized).toContain('tool results reach this model as text only');
  });

  it('native lifts tool-result images onto one labelled user message after the tool message', () => {
    const out = toOpenAIMessages([
      { role: 'user', content: toolResultBlock('shot_1', [{ type: 'text', text: 'Screenshot' }, imageBlock()]) },
    ], 'native');
    expect(out).toEqual([
      {
        role: 'tool',
        tool_call_id: 'shot_1',
        content: JSON.stringify([
          { type: 'text', text: 'Screenshot' },
          { type: 'text', text: toolResultImageAttachedText(1, 1) },
        ]),
      },
      {
        role: 'user',
        content: [
          { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
          { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        ],
      },
    ]);
  });

  it('keeps parallel results split across two messages together after both tool messages', () => {
    const out = toOpenAIMessages([
      { role: 'assistant', content: [callBlock('shot_1'), callBlock('shot_2')] },
      { role: 'user', content: toolResultBlock('shot_1', [imageBlock()]) },
      { role: 'user', content: toolResultBlock('shot_2', [imageBlock()]) },
    ], 'native');
    expect(out.map((m) => m.role)).toEqual(['assistant', 'tool', 'tool', 'user']);
    expect(out[1]!.tool_call_id).toBe('shot_1');
    expect(out[2]!.tool_call_id).toBe('shot_2');
    expect(out[3]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: '[image 1 of 2, from tool call shot_1]' },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        { type: 'text', text: '[image 2 of 2, from tool call shot_2]' },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
      ],
    });
  });

  it('folds an interloper text in a tool-result message into the one user message, after the images', () => {
    const out = toOpenAIMessages([
      { role: 'user', content: toolResultBlock('shot_1', [{ type: 'text', text: 'Screenshot' }, imageBlock()], [
        { type: 'text', text: 'What do you see?' },
      ]) },
    ], 'native');
    expect(out.map((m) => m.role)).toEqual(['tool', 'user']);
    expect(out[1]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
        { type: 'image_url', image_url: { url: PNG_DATA_URL } },
        { type: 'text', text: 'What do you see?' },
      ],
    });
  });

  it.each([
    ['https URL', 'https://example.com/cat.png', 'https://example.com/cat.png'],
    ['data: URL', PNG_DATA_URL, PNG_DATA_URL],
  ])('lifts a %s-source image', (_name, url, expected) => {
    const out = toOpenAIMessages([
      {
        role: 'user',
        content: toolResultBlock('shot_1', [{ type: 'text', text: 'shot' }, { type: 'image', source: { type: 'url', url } }]),
      },
    ], 'native');
    expect(out[1]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: toolResultImageLabel(1, 1, 'shot_1') },
        { type: 'image_url', image_url: { url: expected } },
      ],
    });
  });

  it('lifts generated_image and MCP-shaped images passed straight to toOpenAIMessages', () => {
    const out = toOpenAIMessages([
      {
        role: 'user',
        content: toolResultBlock('shot_1', [
          { type: 'generated_image', data: PNG, mimeType: 'image/png' } as ContentBlock,
          { type: 'image', data: PNG, mimeType: 'image/png' } as unknown as ContentBlock,
        ]),
      },
    ], 'native');
    expect(out.map((m) => m.role)).toEqual(['tool', 'user']);
    const parts = out[1]!.content as Array<{ type: string; image_url?: { url: string } }>;
    expect(parts.filter((p) => p.type === 'image_url').map((p) => p.image_url!.url)).toEqual([PNG_DATA_URL, PNG_DATA_URL]);
    expect(out[0]!.content).not.toContain(PNG);
  });

  it('explicit text-only keeps the placeholder and sends no image_url part', () => {
    const out = toOpenAIMessages([
      { role: 'user', content: toolResultBlock('shot_1', [{ type: 'text', text: 'Screenshot' }, imageBlock()]) },
    ], 'text-only');
    const serialized = JSON.stringify(out);
    expect(serialized).not.toContain('image_url');
    expect(serialized).not.toContain(PNG);
    expect(serialized).toContain('tool results reach this model as text only');
  });
});
