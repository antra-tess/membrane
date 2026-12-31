/**
 * One JSON Schema node inside a tool's inputSchema.
 *
 * `type` is optional and may be an array because JSON Schema spells the same
 * declaration several ways: `{type:'string'}`, `{type:['string','null']}`,
 * `{anyOf:[{type:'string'},{type:'null'}]}` and `{$ref:'#/$defs/X'}` all
 * declare a parameter.
 */
export interface ToolParameter {
  type?: string | string[];
  description?: string;
  enum?: string[];
  items?: ToolParameter;
  properties?: Record<string, ToolParameter>;
  required?: string[];
  anyOf?: ToolParameter[];
  oneOf?: ToolParameter[];
  allOf?: ToolParameter[];
  $ref?: string;
}

export interface ToolDefinition {
  name: string;
  description: string;
  inputSchema: {
    type: 'object';
    properties?: Record<string, ToolParameter>;
    required?: string[];
    /** Root-level unions: the params live inside the variants, not in `properties`. */
    anyOf?: ToolParameter[];
    oneOf?: ToolParameter[];
    allOf?: ToolParameter[];
    /** `$ref` targets, both spellings. */
    definitions?: Record<string, ToolParameter>;
    $defs?: Record<string, ToolParameter>;
  };
  /**
   * Ask the provider to send this tool's arguments as the model writes them,
   * instead of holding each parameter's value until it is complete: native
   * tool mode sends the tool with Anthropic's `eager_input_streaming: true`
   * (fine-grained tool streaming). With `emitToolInputDeltas`, the call's
   * fragments then arrive while a long argument is still being written.
   *
   * The API doesn't validate input it streams this way, so a call's
   * arguments can come out as invalid JSON (see `emitToolInputDeltas`).
   * The Anthropic and Bedrock adapters send the field, and report the
   * fragments (Bedrock leaves it out for Sonnet 4.5, which refuses it there);
   * the OpenAI-family and Gemini adapters build their own tool
   * shape and leave it out. A tool defined mid-conversation (`defineTools`)
   * is sent without it.
   */
  eagerInputStreaming?: boolean;
}

export interface ToolCall {
  id: string;
  name: string;
  input: Record<string, unknown>;
  /**
   * The call's tool_use block's marker (ToolUseContent.unparseableInput):
   * present, even as the empty string, when `input` isn't the model's
   * arguments. It holds the arguments as they came, as JSON when they came as
   * a value, or, on a call marked because its stream broke the API's block
   * order, as JSON when they had parsed. On each call of an XML-mode
   * function_calls block refused whole, it holds that block's raw text, the
   * same for each of its calls, and `unparseableReason` says why. An executor
   * can answer the model with an error result instead of running the call
   * with `{}`.
   */
  unparseableInput?: string;
  /**
   * Present only with `unparseableInput`: why `input` isn't the model's
   * arguments, as a sentence an executor can give the model. Set on every
   * call of an XML-mode function_calls block refused whole
   * (ToolUseContent.unparseableInput says when one is), and kept as given
   * where an adapter marks a call with a sentence of its own.
   */
  unparseableReason?: string;
}

export interface ToolResult {
  toolUseId: string;
  /**
   * Tool name, for the legacy XML result rendering
   * (`<result><tool_name>…</tool_name><stdout>…</stdout></result>`).
   * Optional: XML paths backfill it from the round's parsed calls when the
   * executor didn't supply it.
   */
  toolName?: string;
  /**
   * Result content - can be string or structured content blocks (for images).
   * In an XML tool loop, the first result of a round with images that can be
   * sent has them sent as images, in a user turn of their own (see
   * ToolResultContent.rawXmlImagesAt); other images are noted in text. For
   * native mode, passed as content blocks.
   */
  content: string | ToolResultContentBlock[];
  isError?: boolean;
}

/**
 * Content block types allowed in tool results
 */
export type ToolResultContentBlock =
  | { type: 'text'; text: string }
  | { type: 'image'; source: { type: 'base64'; data: string; mediaType: string } };

export interface ToolContext {
  /** The raw text that contained the tool calls */
  rawText: string;

  /** Text before the tool calls (already streamed to user) */
  preamble: string;

  /**
   * XML mode only: THIS round's model-authored text — the slice of the
   * turn between the end of the previous round's injected results and this
   * round's <function_calls> opener. Unlike `preamble` (cumulative: the
   * whole turn so far, including harness-injected <function_results> XML),
   * this never repeats earlier rounds and never contains injected results.
   * Consumers persisting per-round assistant text must prefer this field —
   * persisting the cumulative `preamble` per round stores each round's text
   * N times and re-persists injected results as model text.
   */
  roundPreamble?: string;

  /** Current depth in tool execution loop */
  depth: number;

  /** Previous tool results in this execution chain */
  previousResults: ToolResult[];

  /** Accumulated output so far */
  accumulated: string;

  /**
   * Normalized content blocks of the current assistant round, in provider
   * order (thinking / redacted_thinking / text / tool_use). Present on the
   * native-tools yielding path. Consumers persisting the assistant turn
   * should use these verbatim instead of rebuilding from `preamble` +
   * `calls`, which drops thinking blocks and their signatures and reorders
   * what survives.
   *
   * Provider order is a content-correctness requirement, not something
   * today's API enforces: preserve it. A signature validates against the
   * content that produced it, and stricter validation has existed in earlier
   * Anthropic generations and in vendor front-ends (Bedrock and gateway
   * variants).
   */
  roundContent?: import('./content.js').ContentBlock[];

  /**
   * Yielding paths: whether this path can carry `injectedMessages` supplied
   * in reply to this event, if another round starts. A capability, not a
   * promise of a next request: the round report (`UsageEvent.round`) says
   * what a round actually carried. True on the native path, false on the XML
   * prefill path.
   */
  supportsInjectedMessages?: boolean;
}

export interface ParsedToolCalls {
  /** Parsed tool calls */
  calls: ToolCall[];
  
  /** Text before the tool calls block */
  beforeText: string;
  
  /** Text after the tool calls block */
  afterText: string;
  
  /** The full matched tool calls XML block */
  fullMatch: string;
}
