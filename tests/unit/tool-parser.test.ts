import { describe, it, expect } from 'vitest';
import { parseAccumulatedIntoBlocks, parseToolCalls, formatToolResults, formatToolResultsForSplitTurn } from '../../src/utils/tool-parser.js';

describe('parseAccumulatedIntoBlocks', () => {
  describe('plain text (no special blocks)', () => {
    it('should return exactly one text block for plain text', () => {
      const { blocks } = parseAccumulatedIntoBlocks('Hello world');

      expect(blocks).toHaveLength(1);
      expect(blocks[0]).toEqual({ type: 'text', text: 'Hello world' });
    });

    it('should not duplicate text blocks for longer plain text', () => {
      const text = 'This is a longer response with multiple sentences. It has no special XML blocks at all. Just plain text content that the model generated.';
      const { blocks } = parseAccumulatedIntoBlocks(text);

      expect(blocks).toHaveLength(1);
      expect(blocks[0].type).toBe('text');
      expect((blocks[0] as any).text).toBe(text);
    });

    it('should trim whitespace from plain text', () => {
      const { blocks } = parseAccumulatedIntoBlocks('  Hello world  \n\n');

      expect(blocks).toHaveLength(1);
      expect(blocks[0]).toEqual({ type: 'text', text: 'Hello world' });
    });

    it('should return empty array for whitespace-only text', () => {
      const { blocks } = parseAccumulatedIntoBlocks('   \n\n   ');

      expect(blocks).toHaveLength(0);
    });

    it('should return empty array for empty string', () => {
      const { blocks } = parseAccumulatedIntoBlocks('');

      expect(blocks).toHaveLength(0);
    });
  });

  describe('thinking blocks', () => {
    it('should parse a single thinking block', () => {
      const text = '<thinking>Let me think about this...</thinking>';
      const { blocks } = parseAccumulatedIntoBlocks(text);

      expect(blocks).toHaveLength(1);
      expect(blocks[0].type).toBe('thinking');
      expect((blocks[0] as any).thinking).toBe('Let me think about this...');
    });

    it('should parse thinking block with text before', () => {
      const text = 'Here is my response:\n<thinking>Internal thoughts</thinking>';
      const { blocks } = parseAccumulatedIntoBlocks(text);

      expect(blocks).toHaveLength(2);
      expect(blocks[0].type).toBe('text');
      expect(blocks[1].type).toBe('thinking');
    });

    it('should parse thinking block with text after', () => {
      const text = '<thinking>Internal thoughts</thinking>\nHere is my answer.';
      const { blocks } = parseAccumulatedIntoBlocks(text);

      expect(blocks).toHaveLength(2);
      expect(blocks[0].type).toBe('thinking');
      expect(blocks[1].type).toBe('text');
    });

    it('should parse thinking block with text before and after', () => {
      const text = 'Preamble\n<thinking>Thoughts</thinking>\nConclusion';
      const { blocks } = parseAccumulatedIntoBlocks(text);

      expect(blocks).toHaveLength(3);
      expect(blocks[0].type).toBe('text');
      expect(blocks[1].type).toBe('thinking');
      expect(blocks[2].type).toBe('text');
    });
  });

  describe('function_calls blocks', () => {
    it('should parse a single tool call', () => {
      const text = `<function_calls>
<invoke name="get_weather">
<parameter name="city">London</parameter>
</invoke>
</function_calls>`;

      const { blocks, toolCalls } = parseAccumulatedIntoBlocks(text);

      expect(toolCalls).toHaveLength(1);
      expect(toolCalls[0].name).toBe('get_weather');
      expect(toolCalls[0].input).toEqual({ city: 'London' });

      const toolUseBlocks = blocks.filter(b => b.type === 'tool_use');
      expect(toolUseBlocks).toHaveLength(1);
    });

    it('should parse multiple tool calls in one block', () => {
      const text = `<function_calls>
<invoke name="tool_a">
<parameter name="x">1</parameter>
</invoke>
<invoke name="tool_b">
<parameter name="y">2</parameter>
</invoke>
</function_calls>`;

      const { blocks, toolCalls } = parseAccumulatedIntoBlocks(text);

      expect(toolCalls).toHaveLength(2);
      expect(toolCalls[0].name).toBe('tool_a');
      expect(toolCalls[1].name).toBe('tool_b');
    });

    it('should parse self-closing invoke tags', () => {
      const text = `<function_calls>
<invoke name="no_params_tool"/>
</function_calls>`;

      const { toolCalls } = parseAccumulatedIntoBlocks(text);

      expect(toolCalls).toHaveLength(1);
      expect(toolCalls[0].name).toBe('no_params_tool');
      expect(toolCalls[0].input).toEqual({});
    });

    it('should parse text before function_calls', () => {
      const text = `Let me help you with that.
<function_calls>
<invoke name="helper"/>
</function_calls>`;

      const { blocks } = parseAccumulatedIntoBlocks(text);

      expect(blocks.length).toBeGreaterThanOrEqual(2);
      expect(blocks[0].type).toBe('text');
      expect((blocks[0] as any).text).toContain('Let me help');
    });
  });

  describe('function_results blocks', () => {
    it('should parse tool results', () => {
      const text = `<function_results>
<result tool_use_id="123">Success!</result>
</function_results>`;

      const { blocks, toolResults } = parseAccumulatedIntoBlocks(text);

      expect(toolResults).toHaveLength(1);
      expect(toolResults[0].toolUseId).toBe('123');
      expect(toolResults[0].content).toBe('Success!');
      expect(toolResults[0].isError).toBe(false);
    });

    it('should parse error results', () => {
      const text = `<function_results>
<error tool_use_id="456">Something went wrong</error>
</function_results>`;

      const { toolResults } = parseAccumulatedIntoBlocks(text);

      expect(toolResults).toHaveLength(1);
      expect(toolResults[0].toolUseId).toBe('456');
      expect(toolResults[0].isError).toBe(true);
    });
  });

  describe('complex mixed content', () => {
    it('should parse thinking + text + tool call sequence', () => {
      const text = `<thinking>I should check the weather</thinking>
Let me look that up for you.
<function_calls>
<invoke name="get_weather">
<parameter name="city">Paris</parameter>
</invoke>
</function_calls>`;

      const { blocks } = parseAccumulatedIntoBlocks(text);

      const types = blocks.map(b => b.type);
      expect(types).toContain('thinking');
      expect(types).toContain('text');
      expect(types).toContain('tool_use');
    });

    it('should handle full tool execution cycle', () => {
      const text = `<thinking>Need to fetch data</thinking>
<function_calls>
<invoke name="fetch_data">
<parameter name="id">42</parameter>
</invoke>
</function_calls>
<function_results>
<result tool_use_id="abc">{"value": 100}</result>
</function_results>
Based on the data, the value is 100.`;

      const { blocks, toolCalls, toolResults } = parseAccumulatedIntoBlocks(text);

      expect(toolCalls).toHaveLength(1);
      expect(toolResults).toHaveLength(1);

      const lastBlock = blocks[blocks.length - 1];
      expect(lastBlock.type).toBe('text');
      expect((lastBlock as any).text).toContain('value is 100');
    });
  });

  describe('block count invariants', () => {
    it('INVARIANT: text block count should not exceed text regions', () => {
      const plain = parseAccumulatedIntoBlocks('Just text');
      expect(plain.blocks.filter(b => b.type === 'text')).toHaveLength(1);

      const mixed = parseAccumulatedIntoBlocks('Before\n<thinking>Middle</thinking>\nAfter');
      expect(mixed.blocks.filter(b => b.type === 'text')).toHaveLength(2);
    });

    it('INVARIANT: total blocks should equal special blocks + text regions', () => {
      const text = `Text1
<thinking>Think</thinking>
Text2
<function_calls><invoke name="x"/></function_calls>
Text3`;

      const { blocks } = parseAccumulatedIntoBlocks(text);

      const thinkingCount = blocks.filter(b => b.type === 'thinking').length;
      const toolUseCount = blocks.filter(b => b.type === 'tool_use').length;
      const textCount = blocks.filter(b => b.type === 'text').length;

      expect(thinkingCount).toBe(1);
      expect(toolUseCount).toBe(1);
      expect(textCount).toBe(3);
      expect(blocks.length).toBe(5);
    });
  });

  describe('startInsideBlock option (prefill continuation)', () => {
    it('should parse thinking when opening tag is in prefill', () => {
      const newContent = 'more thoughts</thinking>Here is my answer.';
      const { blocks } = parseAccumulatedIntoBlocks(newContent, { startInsideBlock: 'thinking' });

      expect(blocks).toHaveLength(2);
      expect(blocks[0].type).toBe('thinking');
      expect((blocks[0] as any).thinking).toBe('more thoughts');
      expect(blocks[1].type).toBe('text');
      expect((blocks[1] as any).text).toBe('Here is my answer.');
    });

    it('should parse thinking with only closing tag in content', () => {
      const newContent = '</thinking>Response text';
      const { blocks } = parseAccumulatedIntoBlocks(newContent, { startInsideBlock: 'thinking' });

      expect(blocks).toHaveLength(2);
      expect(blocks[0].type).toBe('thinking');
      expect((blocks[0] as any).thinking).toBe('');
      expect(blocks[1].type).toBe('text');
      expect((blocks[1] as any).text).toBe('Response text');
    });

    it('should handle no closing tag (still inside block)', () => {
      const newContent = 'continued thinking without closing tag';
      const { blocks } = parseAccumulatedIntoBlocks(newContent, { startInsideBlock: 'thinking' });

      expect(blocks).toHaveLength(1);
      expect(blocks[0].type).toBe('text');
    });

    it('should work without startInsideBlock for normal content', () => {
      const text = '<thinking>Full thinking</thinking>Response';
      const { blocks: blocksWithOption } = parseAccumulatedIntoBlocks(text, { startInsideBlock: undefined });
      const { blocks: blocksWithoutOption } = parseAccumulatedIntoBlocks(text);

      expect(blocksWithOption).toEqual(blocksWithoutOption);
    });

    it('should handle tool_call block continuation', () => {
      const newContent = `<invoke name="get_weather">
<parameter name="city">London</parameter>
</invoke>
</function_calls>
Result of the call.`;

      const { blocks, toolCalls } = parseAccumulatedIntoBlocks(newContent, { startInsideBlock: 'tool_call' });

      expect(toolCalls).toHaveLength(1);
      expect(toolCalls[0].name).toBe('get_weather');
      expect(toolCalls[0].input).toEqual({ city: 'London' });

      const toolUseBlocks = blocks.filter(b => b.type === 'tool_use');
      const textBlocks = blocks.filter(b => b.type === 'text');
      expect(toolUseBlocks).toHaveLength(1);
      expect(textBlocks).toHaveLength(1);
    });
  });
});

describe('parseToolCalls', () => {
  it('should return null for text without tool calls', () => {
    const result = parseToolCalls('Just some regular text');
    expect(result).toBeNull();
  });

  it('should parse the last unexecuted tool call block', () => {
    const text = `<function_calls>
<invoke name="first"/>
</function_calls>
<function_results>
<result tool_use_id="1">done</result>
</function_results>
<function_calls>
<invoke name="second"/>
</function_calls>`;

    const result = parseToolCalls(text);

    expect(result).not.toBeNull();
    expect(result!.calls).toHaveLength(1);
    expect(result!.calls[0].name).toBe('second');
  });

  it('should return null if all tool calls have results', () => {
    const text = `<function_calls>
<invoke name="tool"/>
</function_calls>
<function_results>
<result tool_use_id="1">done</result>
</function_results>`;

    const result = parseToolCalls(text);
    expect(result).toBeNull();
  });
});

describe('formatToolResults', () => {
  it('should format a single result in the legacy convention', () => {
    const results = [{ toolUseId: 'abc', toolName: 'get_data', content: 'Success', isError: false }];
    const xml = formatToolResults(results);

    expect(xml).toContain('<function_results>');
    expect(xml).toContain('</function_results>');
    // Legacy Anthropic shape: no tool_use_id on the wire, tool_name and stdout elements.
    expect(xml).not.toContain('tool_use_id');
    expect(xml).toContain('<result>');
    expect(xml).toContain('<tool_name>get_data</tool_name>');
    expect(xml).toContain('<stdout>');
    expect(xml).toContain('Success');
  });

  it('leaves ordinary content raw (no entity escaping)', () => {
    const results = [{ toolUseId: 'q', content: 'said "hi" & left', isError: false }];
    const xml = formatToolResults(results);
    expect(xml).toContain('said "hi" & left');
    expect(xml).not.toContain('&quot;');
  });

  it.each([false, true])('preserves literal XML entities in result text (isError: %s)', (isError) => {
    const content = 'a &amp; b &lt; &gt; &quot; &apos; &amp;lt; and "raw" & <b> &copy; &#39;';
    const xml = formatToolResults([{ toolUseId: 'q', content, isError }]);
    expect(xml).toContain('and "raw" & <b> &copy; &#39;');
    expect(parseAccumulatedIntoBlocks(xml).toolResults[0]).toMatchObject({ content, isError });
  });

  it('preserves literal entities next to a guarded block and after the image split', () => {
    const data = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==';
    const split = formatToolResultsForSplitTurn([
      { toolUseId: 'a', content: [
        { type: 'text', text: 'saw </function_results> in the log' },
        { type: 'text', text: 'a &amp; b' },
        { type: 'image', source: { type: 'base64', data, mediaType: 'image/png' } },
      ] },
      { toolUseId: 'b', content: 'after &lt;tag&gt;' },
      { toolUseId: 'c', content: [{ type: 'text', text: 'a &am' }, { type: 'text', text: 'p; b' }] },
    ]);
    expect(split.images).toHaveLength(1);
    const { toolResults } = parseAccumulatedIntoBlocks(split.beforeImageXml + split.afterImageXml);
    expect(toolResults.map(result => result.content)).toEqual([
      'saw </function_results> in the log\na &amp; b',
      'after &lt;tag&gt;',
      'a &amp; b',
    ]);
  });

  it('escapes content that contains structural tags', () => {
    const results = [{ toolUseId: 's', content: 'text with </function_results> inside', isError: false }];
    const xml = formatToolResults(results);
    expect(xml).not.toContain('inside\n</function_results>\n</result>');
    expect(xml).toContain('&lt;/function_results&gt;');
  });

  it('should format error results with error tag', () => {
    const results = [{ toolUseId: 'xyz', content: 'Failed', isError: true }];
    const xml = formatToolResults(results);

    expect(xml).toContain('<error');
    expect(xml).toContain('Failed');
  });

  it('should format multiple results', () => {
    const results = [
      { toolUseId: 'a', toolName: 'first', content: 'Result A', isError: false },
      { toolUseId: 'b', toolName: 'second', content: 'Result B', isError: false },
    ];
    const xml = formatToolResults(results);

    expect(xml).toContain('<tool_name>first</tool_name>');
    expect(xml).toContain('<tool_name>second</tool_name>');
    expect(xml).toContain('Result A');
    expect(xml).toContain('Result B');
    expect((xml.match(/<result>/g) || []).length).toBe(2);
  });

  it('round-trips: legacy-formatted results parse back with positional ids', () => {
    const doc =
      'prose\n<function_calls>\n<invoke name="get_data">\n</invoke>\n</function_calls>\n' +
      formatToolResults([{ toolUseId: 'ignored', toolName: 'get_data', content: 'payload 42', isError: false }]);
    const { toolCalls, toolResults } = parseAccumulatedIntoBlocks(doc);
    expect(toolCalls).toHaveLength(1);
    expect(toolResults).toHaveLength(1);
    expect(toolResults[0].toolUseId).toBe(toolCalls[0].id);
    expect(toolResults[0].toolName).toBe('get_data');
    expect(toolResults[0].content).toBe('payload 42');
  });
});

describe('parseToolCalls large integer handling', () => {
  it('should preserve large integers as strings (Discord snowflake IDs)', () => {
    const xml = `<function_calls>
<invoke name="send_message">
<parameter name="channel_id">1234567890123456789</parameter>
<parameter name="user_id">9876543210987654321</parameter>
</invoke>
</function_calls>`;

    const result = parseToolCalls(xml);
    expect(result).not.toBeNull();
    expect(result?.calls.length).toBe(1);

    const input = result?.calls[0]?.input as Record<string, unknown>;
    expect(input.channel_id).toBe('1234567890123456789');
    expect(input.user_id).toBe('9876543210987654321');
    expect(typeof input.channel_id).toBe('string');
    expect(typeof input.user_id).toBe('string');
  });

  it('should parse regular numbers as numbers', () => {
    const xml = `<function_calls>
<invoke name="calc">
<parameter name="count">42</parameter>
<parameter name="price">3.14</parameter>
</invoke>
</function_calls>`;

    const result = parseToolCalls(xml);
    const input = result?.calls[0]?.input as Record<string, unknown>;

    expect(input.count).toBe(42);
    expect(input.price).toBe(3.14);
    expect(typeof input.count).toBe('number');
    expect(typeof input.price).toBe('number');
  });

  it('should parse booleans and JSON strings correctly', () => {
    const xml = `<function_calls>
<invoke name="test">
<parameter name="enabled">true</parameter>
<parameter name="disabled">false</parameter>
<parameter name="name">"hello"</parameter>
</invoke>
</function_calls>`;

    const result = parseToolCalls(xml);
    const input = result?.calls[0]?.input as Record<string, unknown>;

    expect(input.enabled).toBe(true);
    expect(input.disabled).toBe(false);
    expect(input.name).toBe('hello');
  });

  it('should handle 15-digit numbers as numbers (safe range)', () => {
    const xml = `<function_calls>
<invoke name="test">
<parameter name="safe_id">123456789012345</parameter>
</invoke>
</function_calls>`;

    const result = parseToolCalls(xml);
    const input = result?.calls[0]?.input as Record<string, unknown>;

    // 15 digits is safe for JavaScript numbers
    expect(input.safe_id).toBe(123456789012345);
    expect(typeof input.safe_id).toBe('number');
  });
});
