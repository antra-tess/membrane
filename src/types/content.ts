import type { ToolDefinition } from './tools.js';

export interface CacheControl {
  type: 'ephemeral';
  /** TTL for cache - '5m' (default) or '1h' for extended caching */
  ttl?: '5m' | '1h';
}

export interface Base64Source {
  type: 'base64';
  data: string;
  mediaType: string;
}

export interface UrlSource {
  type: 'url';
  url: string;
}

export type MediaSource = Base64Source | UrlSource;

export interface TextContent {
  type: 'text';
  text: string;
  /** Cache control for Anthropic prompt caching */
  cache_control?: CacheControl;
  /**
   * Opaque provider-native item this block was derived from (e.g. an OpenAI
   * Responses output item, or an Anthropic server-tool block). Formatters
   * for its own wire replay it verbatim, except a Responses function or custom
   * tool output whose call isn't in the input, which is left out unless a
   * compaction item comes before it, the input holds an `item_reference`, or
   * the request continues an earlier response (`previous_response_id` or
   * `conversation` in `providerParams`); other providers must ignore it. A
   * zero-width carrier (`text: ''` plus `rawItem`) has no normalized
   * equivalent. Membrane's build for an adapter that declares
   * `replaysAnthropicServerBlocks` (AnthropicAdapter) sends one holding an
   * Anthropic server-tool block as that block, in the assistant turn that
   * produced it, unless the block can't
   * go alone there: a server call with no result after it in its turn, or a
   * result with no call before it, is left out and its message reported, and
   * the request's final message, if it's the assistant's, keeps its lone
   * calls. Membrane's build for any other adapter, Bedrock's included, leaves
   * it out; an adapter's own `buildRequest` sends what it is given. Every
   * Anthropic-shaped build filters out any other carrier, since Anthropic
   * rejects empty text blocks. Text serializations leave it out.
   *
   * Where it is replayed, it goes out in place of this block's other fields,
   * which are not read: a consumer that changes the block's content
   * (compression, redaction) must drop or replace `rawItem` too, or the
   * change won't reach the provider, and round reports count the block as
   * carried when its item is. A path that leaves out a
   * zero-width carrier reports its message altered.
   */
  rawItem?: unknown;
}

export interface ImageContent {
  type: 'image';
  source: MediaSource;
  tokenEstimate?: number;
  /** Original URL of the image (e.g., Discord CDN). Used by providers that
   *  can auto-fetch URLs from text (like Gemini 3.x) when inlineData is
   *  not viable (e.g., missing thought_signature on model-role images). */
  sourceUrl?: string;
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface DocumentContent {
  type: 'document';
  source: Base64Source;
  filename?: string;
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface AudioContent {
  type: 'audio';
  source: Base64Source;
  duration?: number; // seconds
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface VideoContent {
  type: 'video';
  source: Base64Source;
  duration?: number; // seconds
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface GeneratedImageContent {
  type: 'generated_image';
  data: string;
  mimeType: string;
  isPreview?: boolean; // Streaming: preview vs final
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface ToolUseContent {
  type: 'tool_use';
  id: string;
  name: string;
  input: Record<string, unknown>;
  /**
   * Verbatim document text this call was parsed from in prefill/XML mode:
   * the full `<function_calls>…</function_calls>` block, shared by every
   * invoke parsed from that block. Prefill formatters replay it exactly
   * instead of synthesizing a rendering. Absent on native-tools blocks and on
   * legacy stored blocks.
   *
   * Replayed in place of the block's other fields (`name`, `input`), which
   * the prefill path then doesn't read: a consumer that changes the call
   * (truncating its input, say) must drop or replace `rawXml` too, or the
   * change won't reach the provider, and round reports count the block as
   * carried when its raw text is.
   */
  rawXml?: string;
  /**
   * The model's arguments as they came, kept verbatim, when they weren't a
   * JSON object.
   *
   * Present when the argument text a provider sent didn't parse, or parsed to
   * something other than an object (null, a number, a string, a boolean or an
   * array), and when an Anthropic or Bedrock stream ended before a call's
   * block finished (no content_block_stop), whatever had arrived of its
   * arguments, even nothing: then it is the empty string. A call truncated by
   * max_tokens is the usual cause. Where arguments come as a value rather
   * than text (Gemini's, or an `input` that isn't an object), it holds that
   * value as JSON. It is also set on every tool_use block of a streamed
   * Anthropic or Bedrock response whose block events broke the API's order
   * (a block started while another was open or out of index order, a delta
   * or stop while no block was open or for a block other than the open one,
   * or a delta a tool call can't take), holding the arguments the
   * call had, as JSON when they had parsed: such a stream can't vouch for
   * which call any arguments belong to, so none of its calls is taken as
   * complete. (In Bedrock a start above the next index fails the call
   * instead, over the block it skipped.)
   * `input` is then `{}`, or for a streamed Anthropic or Bedrock call
   * whatever its content_block_start carried: a wire-valid tool call with
   * empty arguments, indistinguishable from a genuine no-arg call
   * once it is written to durable history. Presence of this field, the empty
   * string included, means `input` is NOT the model's arguments, so a
   * consumer can refuse the block (or attempt its own repair) instead of
   * trusting a plausible `{}`. The call's ToolCall carries it too. A
   * request sends `input` as stored, so round reports don't count a marked
   * call as altered: this field records the replacement.
   * In XML tool mode it is also set on every call of a function_calls block
   * refused whole, holding the block's raw text, with `input` `{}`: none of
   * the block's calls is taken as the model's. A block is refused whole when
   * its tags break the format (an invoke with no closing tag; a value holding
   * an opening tag the block itself reads as a parameter's or an invoke's,
   * or an invoke's closing tag; a parameter given twice; text inside an
   * invoke outside its parameter elements; or a stray tag outside every
   * invoke, an invoke opener whose name can't be read included), or when its
   * opening tag comes while an earlier function_calls opening tag is still
   * unclosed: an earlier block was cut off, one of its values held the tag,
   * or text before the block named it. Its calls are then the named invoke
   * openers after that tag, and its raw text starts there. In a stream that
   * earlier tag may be in an earlier turn, a user's message included, but
   * only in the text the stream parses: the request's assistant prefill,
   * which holds the conversation after the last cache breakpoint, with prompt
   * caching on, the default, and after the last image the request sends.
   * `complete()` reads only its own output, so it refuses only when the
   * earlier tag is in that output.
   */
  unparseableInput?: string;

  /**
   * Present only with `unparseableInput`: why `input` isn't the model's
   * arguments, as a sentence an executor can give the model. Membrane's own,
   * on a refused XML block, locates what broke by invoke position where it
   * can, names a tool or parameter only where that name is a plain
   * identifier, names tags in words, and quotes none of the call's values. A
   * sentence an adapter gives with a call it marks itself is kept as given.
   */
  unparseableReason?: string;

  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface ToolResultContent {
  type: 'tool_result';
  toolUseId: string;
  /** Tool name; XML replay renders it as the `<tool_name>` element. */
  toolName?: string;
  content: string | ContentBlock[];
  isError?: boolean;
  /**
   * Verbatim document text this result was parsed from in prefill/XML mode:
   * the full `<function_results>…</function_results>` block as the harness
   * originally placed it in the document, shared by every result parsed
   * from that block. Replayed exactly on the prefill path, in
   * place of the block's other fields (`content`, `toolName`, `isError`): a
   * consumer that changes the result (truncating it, say) must drop or
   * replace `rawXml` too, or the change won't reach the provider, and round
   * reports count the block as carried when its raw text is. Where
   * `rawXmlImagesAt` is set, the replay can also send the images the turn
   * sent, from `content`, at that place (see there).
   */
  rawXml?: string;
  /**
   * Set on the result whose images an XML tool loop sent in a user turn of
   * their own, splitting its results block: the offset in `rawXml` where the
   * split fell. Its `content` then holds what the tool returned, images
   * included. The prefill path replays `rawXml` split at that offset, with
   * the images from `content` that an XML split sends (the accepted image
   * formats) between the two parts, as the turn sent it, and the images are
   * carried with the raw text. It sends `rawXml` whole instead when the
   * offset no longer falls where a result or error in the block closes, or when
   * `content` holds no image a split sends; if `content` still holds an image
   * then, the request leaves it out and the round report counts the message
   * altered. A message that also carries images of its own goes to the
   * provider as one user turn, with these images where the split fell. What
   * the turn added after the block, such as the thinking opener a thinking
   * turn writes there, replays as it did before. A consumer that changes the
   * result, removing an image included, drops this with `rawXml`: the result
   * then renders from `content`, with a note where an image isn't sent.
   * Results with the same `rawXml` replay as one block, its text sent once,
   * for as many results as the parser reads from that text; more results
   * with the same text are another round's, and replay as a block of their
   * own, as does a second result with this mark.
   */
  rawXmlImagesAt?: number;
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface ThinkingContent {
  type: 'thinking';
  thinking: string;
  signature?: string;
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

export interface RedactedThinkingContent {
  type: 'redacted_thinking';
  /**
   * Encrypted reasoning payload from the provider. Opaque — must be
   * round-tripped verbatim in assistant turns or the block is worthless
   * (the API decrypts it to reconstruct prior reasoning).
   */
  data: string;
  /** See {@link TextContent.rawItem}. */
  rawItem?: unknown;
}

/**
 * A change, from this point in the conversation on, to the tools the model is
 * offered and to its system text, or to the effort it answers with, made
 * without editing the request's `tools`, `system` or top-level effort, so the
 * prompt cache before it still holds.
 *
 * A message holding one holds nothing else; NativeFormatter refuses a message
 * that mixes it with other blocks. Its participant isn't read: the block's
 * type decides how it goes out.
 *
 * NativeFormatter sends each such message, through AnthropicAdapter, as a
 * mid-conversation `role: 'system'` message: each of `removeTools` as a
 * `tool_removal` naming the tool, then each of `defineTools` as a
 * `tool_addition` carrying its full definition, then each of `addSystem` that
 * isn't only whitespace as a text block (one that is is left out and the
 * message reported altered): that order within each block, and the blocks in the message's
 * order, so a removal in a later block withdraws a tool an earlier one
 * defined. A tool a change defines can be called like one in `tools`, and a
 * call to it comes back under its name. A change of tools or system text goes
 * at the first point at or after its place where the API accepts one: after a
 * user turn, a tool-result turn included, and before an assistant turn or at
 * the end, reading the turns as the adapter's empty-text cleanup leaves them.
 * With no such point, as after a final assistant message, the request is
 * refused before sending.
 *
 * A block carrying `effort` carries nothing else, and its message holds
 * nothing else. NativeFormatter sends it, through AnthropicAdapter, as a
 * `role: 'system'` message with empty content and `output_config: { effort }`,
 * under the beta `mid-conversation-output-config-2026-07-01`. Placed directly
 * after a user turn with new input, it sets the effort for the reply to that
 * turn; anywhere else, it takes effect from the next user turn with new
 * input, and a turn of only tool results isn't new input (Anthropic's effort
 * documentation, "Change effort mid-conversation"). Unlike a change of tools
 * or system text, it goes at its place: right after the turn holding the
 * last block of a message before it, so exactly there unless messages of one
 * role that membrane merges into one turn lie on both sides of it, when it
 * goes after that turn, which by the rule above governs the same reply.
 * Effort changes that land at one place go there first, in the caller's
 * order among them and before any change of tools or system text there, so
 * only the first sits directly after the turn. With no message before it, it
 * goes after any turn the formatter puts ahead of every message (the leading
 * user turn it adds, the context prefix), or first. At the end after an
 * assistant turn it would end the request on that turn, which the API reads
 * as a prefill, so the request is refused before sending; a prefill can
 * carry its effort at the request's top level instead. Its
 * `cacheBreakpoint`, or a boundary at its place, having no block of its own
 * to hold, goes on the last block that can hold one and comes from a message
 * before it, or from a turn the formatter puts ahead of every message; with
 * none, nothing is marked.
 *
 * Through a formatter that doesn't render system changes or an adapter that
 * doesn't send them, Membrane refuses a request that carries a change before
 * sending; of membrane's own, only NativeFormatter renders them and only
 * AnthropicAdapter sends them, and BedrockAdapter also refuses an effort-only
 * message given to it directly. That refusal, the two for a change with no
 * place, and the API's own refusal on a model without mid-conversation system
 * messages or without per-turn effort, or of an effort change under a thinking
 * setting that fixes the effort, are MembraneErrors with
 * `systemChangeRefused: true`. Through NativeFormatter and
 * AnthropicAdapter, a malformed change, mixed with other blocks, carrying
 * `effort` beside another change or an `effort` that isn't one of the five
 * levels, or defining a tool whose wire name another holds, is refused as
 * unsupported, without the flag. Through anything else the refusal for the
 * formatter or adapter comes first, with it, unless the
 * formatter can't carry the request's tools at all (`tools` as the request's
 * changes leave them, definitions added and removals taken away): that refusal
 * comes before it, without the flag, since making the change in `tools` would
 * meet it too.
 */
export interface SystemChangeContent {
  type: 'system_change';
  /** Tools withdrawn from here on, by name. */
  removeTools?: string[];
  /** Tools offered from here on, each by its full definition: a new tool, or a redefinition of one by its name. */
  defineTools?: ToolDefinition[];
  /** System text added from here on, one text block each; only whitespace is left out. */
  addSystem?: string[];
  /** The effort (`output_config.effort`) from here on, as the API applies it (above), in a block carrying nothing else. */
  effort?: 'low' | 'medium' | 'high' | 'xhigh' | 'max';
}

/**
 * Present, as `true`, in releases whose SystemChangeContent carries `effort`. A
 * caller that may run on an earlier release reads it before sending an
 * effort-only change, since an earlier NativeFormatter builds no content from
 * one and leaves it out.
 */
export const SYSTEM_CHANGE_EFFORT = true;

export type ContentBlock =
  | TextContent
  | ImageContent
  | DocumentContent
  | AudioContent
  | VideoContent
  | GeneratedImageContent
  | ToolUseContent
  | ToolResultContent
  | ThinkingContent
  | RedactedThinkingContent
  | SystemChangeContent;

export function isTextContent(block: ContentBlock): block is TextContent {
  return block.type === 'text';
}

export function isImageContent(block: ContentBlock): block is ImageContent {
  return block.type === 'image';
}

export function isDocumentContent(block: ContentBlock): block is DocumentContent {
  return block.type === 'document';
}

export function isAudioContent(block: ContentBlock): block is AudioContent {
  return block.type === 'audio';
}

export function isVideoContent(block: ContentBlock): block is VideoContent {
  return block.type === 'video';
}

export function isGeneratedImageContent(block: ContentBlock): block is GeneratedImageContent {
  return block.type === 'generated_image';
}

export function isToolUseContent(block: ContentBlock): block is ToolUseContent {
  return block.type === 'tool_use';
}

export function isToolResultContent(block: ContentBlock): block is ToolResultContent {
  return block.type === 'tool_result';
}

export function isThinkingContent(block: ContentBlock): block is ThinkingContent {
  return block.type === 'thinking';
}

export function isRedactedThinkingContent(block: ContentBlock): block is RedactedThinkingContent {
  return block.type === 'redacted_thinking';
}

export function isSystemChangeContent(block: ContentBlock): block is SystemChangeContent {
  return block.type === 'system_change';
}

export function isMediaContent(
  block: ContentBlock
): block is ImageContent | DocumentContent | AudioContent | VideoContent {
  return ['image', 'document', 'audio', 'video'].includes(block.type);
}
