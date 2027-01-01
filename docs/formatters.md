# Formatters

Formatters build provider requests, parse responses, encode tool definitions and results, and supply stop sequences. Membrane selects one active formatter for each call. The tool carrier, parser prefill, and actual transport representation are separate facts.

## Tool mode and defaults

Membrane defaults to native tools when the active formatter declares native support. This applies to `complete()`, `stream()`, and `streamYielding()`, with or without a tool list. With the default `AnthropicXmlFormatter`, resolved native mode builds a real native conversation through `NativeFormatter`; it does not manufacture an assistant prefix or the XML transcript's CLI scaffolding.

The mode is selected in this order:

1. An explicit request `toolMode: 'native'` or `'xml'`.
2. The active formatter's explicit constructor `configuredToolMode`.
3. The formatter's declared native capability.

`'auto'` uses that precedence rather than overriding a configured mode. When tools are declared, the selected formatter must support their carrier. A formatter without native support does not necessarily support XML tools.

To retain the transcript-prefill protocol, select XML explicitly on a compatible transport and model:

```typescript
await membrane.stream({
	messages,
	tools,
	toolMode: 'xml',
	config: { model: 'claude-haiku-4-5', maxTokens: 1024 },
});
```

The native and XML paths intentionally produce different request bytes and cache prefixes. Native response text remains text, including XML-looking examples. XML tool decoding, closing-tag reconstruction, and XML diagnostics require a selected XML-capable formatter in XML mode. Plain CompletionsFormatter output follows its own text parser, including final and aborted stream content. To retain the old textual-tool fallback from native `complete()`, select an XML-capable formatter and `toolMode: 'xml'`. Native mode preserves caller-authored assistant-ended history; it does not append an invented user turn or silently re-role that history to satisfy a provider restriction.

Provider block types keep streamed thinking out of a plain formatter’s text parser. Thinking chunks carry non-visible metadata. Received thinking snapshots, signatures, and redacted blocks remain typed in final and partial content. The plain formatter parses visible text spans between those blocks with whole-response context, so internal spaces and newlines retain their positions. Its `rawAssistantText` contains text rather than native thinking or synthetic XML wrappers. Native streams hold the same visible text in `rawAssistantText`, and in a tool round's `preamble` and `accumulated`, while thinking stays in typed content. Native aborted responses also expose observed `partialContent`, including completed rounds and what the current round received: its text and thinking, and each block the provider finished. Explicit XML retains its tagged parser and continuation behavior.

## Available formatters

### AnthropicXmlFormatter

This is Membrane's default formatter. It supports both native tool input and the explicit XML transcript protocol. Native mode uses native role/content blocks, native tool history and thinking, context prefixes, caller stop sequences, and the native media policy. XML mode uses participant-labelled transcript text, `<function_calls>`/`<function_results>`, parser prefill, and an optional literal `<thinking>` prefix.

The following options configure the XML representation:

```typescript
import { AnthropicXmlFormatter } from '@animalabs/membrane';

const formatter = new AnthropicXmlFormatter({
	toolMode: 'xml',
	toolInjectionMode: 'conversation', // or 'system'
	toolInjectionPosition: 10,         // messages from the end
	maxParticipantsForStop: 10,
});
```

Direct `buildMessages()` calls use the constructor's mode unless `BuildOptions.toolMode` supplies one. Membrane resolves the mode once for its selected path and passes it to the build. An explicit constructor mode also participates in Membrane's precedence above.

### NativeFormatter

This formatter maps participants to native user/assistant roles without a manufactured prefill. It supports native API tools, simple two-party or multiuser conversations, context prefixes, and caller-provided stop sequences. Multiuser mode can prefix non-assistant text with a configurable name format:

```typescript
import { NativeFormatter } from '@animalabs/membrane';

const formatter = new NativeFormatter({ nameFormat: '{name}: ' });
```

In simple mode, supply `humanParticipant` and `assistantParticipant`; other participants are rejected, except on a message holding only `system_change` blocks, which goes by its blocks' type. Multiuser mode supports multiple names. Tool-pair normalization and media sanitation run in `buildMessages()`, including on native streaming and yielding paths. Native loop floating-cache placement is a separate post-build operation. Native names use the existing colon-to-double-underscore encoding. Returned calls are matched to declared names so literal double underscores survive. Colliding encoded definitions fail before dispatch.

### CompletionsFormatter

This formatter produces a single-prompt carrier for text-completion use. It supports end-of-turn tokens, configurable name/message separators, participant-derived stop sequences, and image stripping. It encodes neither native nor XML tool definitions, so tool-bearing Membrane requests using it fail with a typed `unsupported` error instead of silently losing the tools.

```typescript
import { CompletionsFormatter } from '@animalabs/membrane';

const formatter = new CompletionsFormatter({
	eotToken: '<|eot|>',
	nameFormat: '{name}: ',
	messageSeparator: '\n\n',
	maxParticipantsForStop: 10,
});
```

A prompt string may seed a parser through `assistantPrefill` without being an assistant-role Messages turn. The actual adapter determines that distinction. `OpenAICompletionsAdapter`, including a renamed instance, uses a prompt endpoint and remains exempt from the Messages-prefill rule. It rejects nonempty native tool lists in `request.tools` or `extra.tools` that it would discard. For XML tools through this adapter, use an XML-capable formatter and an explicit `providerParams.prompt` carrying the tool description; that caller-owned prompt is preserved. The normal normalized-message serialization does not carry the formatter's injected XML definitions.

### OpenAIResponsesFormatter

The Responses formatter owns its provider-native input-item representation, including opaque reasoning and item identity. Membrane keeps its configured formatter authoritative when the Responses adapter requires that representation. It supports native tools, not XML tool definitions.

A document block in a user message goes as a note, `[Document <filename>: <type>, ~<n>KB, not shown to you]`, and the round report counts its message as altered. A base64 PDF goes as an `input_file` part instead where the adapter declares `acceptsInputFiles`. The formatter appends `.pdf` to its filename if missing and uses `document.pdf` for a blank or absent one. `OpenAIResponsesAPIAdapter` declares `acceptsInputFiles` in API mode on OpenAI's own hosts and in subscription mode on its default endpoint; set it in the adapter's config to `true` for another endpoint that takes files, in messages and in tool outputs, or to `false` to send notes only, for documents already in the history too. Code that calls `buildMessages` itself opts in with `inputFiles: {}`. Neither this setting nor the limits below change native items: their `input_file` parts go as given.

A document in a tool result follows the same rules, in the call's `output`, except that one with no inline base64, such as a link or a text document, stays there as its block's JSON. Inline audio, video and generated images there go as notes of the same kind (`[Audio: …]`). A result left out because its call isn't in the input sends none of these, and its files count toward no limit.

A result that is a string goes as it is. An array of blocks goes as an array of parts if it holds an image, or a PDF where files are taken, even one that the limits below then leave a note. Any other array goes as a string, since some compatible servers take nothing else: its JSON, with a text block holding the note in place of each media block. (For a cache breakpoint on GPT-5.6 or later, the adapter makes a string into a one-part array.)

The round report counts a message you supply as altered when a tool result in it is left out, or has a note, or a PDF with an Anthropic `title` or `context`, which isn't sent. It has no entry for the tool-result messages membrane builds from `provideToolResults`.

This starts with a document block that reaches the formatter. A host that turns a channel attachment into text first sends only that text.

A PDF stays a note if it is over `media.documents.maxSizeBytes` (no default), or if it doesn't fit one of the two limits below. PDFs are placed from the newest back to the first that doesn't fit, without changing message order, and every older one is a note. Only a PDF too large for any request, or one the API refused (below), is passed over. So as the conversation grows, a PDF can go from file to note but not back, and each such change ends the prompt cache's match at that message.

- **The request cap.** Membrane budgets the formatter's serialized messages in JavaScript string units (`MEMBRANE_MAX_REQUEST_BYTES`, default 28 × 1024²), not the final HTTP body in bytes. If even the notes don't fit, membrane's default size check still rejects the request.
- **OpenAI's file limits**, whatever the request cap or the endpoint: each file under 50 MB and all of a request's files at most 50 MB together. Membrane counts decoded bytes, 1,000,000 to the MB; OpenAI's guide doesn't say which it counts. Files inline in native items count, except in a left-out tool output. Membrane can't determine the size of files referenced by ID or URL.

**A PDF the API can't read.** Membrane checks only the `%PDF-` prefix. Where the API refuses a request with the code `invalid_file`, and the formatter attached PDFs to it, membrane sends it once more with all of them as notes. This happens on every entry point, with `retry: false` too, but not once a stream has sent something. The error doesn't name the file, so if the retry goes through, membrane works out which PDF to hold back:

- A PDF that went through before isn't blamed while there is a new one to blame. From the next request on it goes as a file again.
- If one PDF is left to blame, it stays a note.
- If several are, later requests try them one at a time, and none beside a newer PDF that hasn't gone through yet. An older one that was never sent can go with them; if that request is refused, it is tried again later too. The good ones come back as files, and each bad one is refused at least once more before it stays a note.

Only after such a refusal does a note become a file again. That includes an older PDF that had no room beside the bad one: a PDF that stays a note takes none.

`Membrane` keeps this in memory, per instance and per model, so a PDF one model refuses still goes to another, and after a restart a bad PDF is refused again. The model is the one the request names, in its config or in `providerParams`, before any `beforeRequest` hook. Code that calls `buildMessages` itself can hold PDFs back with `inputFiles.refused` and `inputFiles.accept`.

Two things aren't checked:

- **Context size.** PDFs in the history go with every request and use input tokens. A byte limit can exclude large files but can't guarantee that even a small PDF fits the model's window. A request that is too long fails with a `context_length` error and isn't sent again with notes: the text may be what has to shrink, and a host that compacts its history needs the error to do so. Membrane also sends no `detail` with a file: by OpenAI's file-inputs guide the default, `auto`, means `high` on GPT-5.6 and later, and `detail: 'low'`, which a `beforeRequest` hook can set on the `input_file` parts, costs fewer tokens.
- **Whether the model takes images.** OpenAI's guide says reading a PDF needs a model with image input. On another model, every request with a PDF may fail.

## Prefill compatibility

Some Anthropic models reject a Messages request whose final role is assistant. The original contribution measured this on 2026-08-25 for Sonnet 4.6, Opus 4.6/4.7/4.8, Sonnet 5, and Fable 5. The maintainer re-measured the table on 2026-09-14 and confirmed Opus 5 and Fable 5.1 as well. On 2026-10-19 Haiku 5.5 refused it too, with no thinking config and with an adaptive or an enabled one, and Sonnet 5.5 refused it with none. Haiku 4.5 and Sonnet 4.5 accepted prefill; Haiku 4.5 also accepted prefill with thinking enabled. Mythos entries in the table remain labelled family inferences rather than new measurements. These live observations belong to the original contribution, the maintainer review and the 2026-10-19 measurement; the correction's tests use mocked transports.

The shared table is `src/registry/model-capabilities.ts`. It recognizes direct and dated IDs, dotted OpenRouter versions, `bedrock:` aliases, Bedrock inference-profile/ARN spellings, and Vertex suffixes. Unknown models retain the legacy capable default.

The Anthropic, Bedrock, OpenRouter, OpenAI Chat, and OpenAI-compatible adapters inspect the final converted model and message tail, after Membrane's `beforeRequest` hook and native parameter overrides. A known incompatible request fails locally with a non-retryable `unsupported` error. The error identifies the model and, for Membrane calls, the selected formatter. Use a native-capable formatter/native mode to avoid a manufactured prefill. If the supplied history itself ends with an assistant turn, provide a genuine user turn or choose a prefill-capable model.

XML streaming runners also declare that their continuation protocol needs assistant prefill. A message adapter can therefore reject an incompatible model before the first provider/tool round even if a custom formatter's first body is user-ended. Each later send is checked again, including plain and image continuations after a model/body override. `complete()` does not declare a future-loop requirement because it does not execute a tool loop.

`ProviderRequestOptions.requestContext` carries `formatterName`, resolved `toolMode`, `toolsDeclared`, and `requiresAssistantPrefill` outside provider JSON and cache receipts. Adapter decorators forward options unchanged, including `promptMessages` when supplied. `OpenAICompletionsAdapter` gives explicit `extra.prompt` and `extra.normalizedMessages` priority over that optional current-loop input. Third-party adapters receive this context and own validation of their final representation; the transport checks described here cover the listed built-ins. A formatter name alone cannot establish transport semantics.

## Prompt caching

Anthropic allows up to four cache-control breakpoints across messages, system content, and tools. A breakpoint on a message covers that message and its preceding prefix.

### Explicit breakpoints

```typescript
const messages: NormalizedMessage[] = [
	{ participant: 'User', content: [...] },
	{ participant: 'Claude', content: [...], cacheBreakpoint: true },
	{ participant: 'User', content: [...] },
	{ participant: 'Claude', content: [...], cacheBreakpoint: true },
	{ participant: 'User', content: [...] },
];
```

### Callback-based breakpoints

A direct formatter build can mark the boundary before a message:

```typescript
const result = formatter.buildMessages(messages, {
	participantMode: 'multiuser',
	assistantParticipant: 'Claude',
	promptCaching: true,
	hasCacheMarker: (_message, index) => index === someDynamicIndex,
});
```

A message of `system_change` blocks never takes such a boundary, since `NativeFormatter` can place a change of tools or system text past later turns, and an effort-only one has no block to hold it: a boundary at a change of tools or system text goes where it would with the request's changes left out. A change of tools or system text takes its own `cacheBreakpoint` with it to where it lands; an effort-only one's, and a boundary at its index, go on the last block that can hold one and comes from a message before it, or from a turn the formatter puts ahead of every message, and with none mark nothing.

With prompt caching enabled, explicit message breakpoints are retained. Under the default `cacheMarkers: 'membrane-system'`, the formatters also mark the context prefix, and system/tool fallback markers depend on the selected representation and existing markers; they are not unconditional extra markers. Under `cacheMarkers: 'cm-owned'`, neither formatter places a system, context-prefix or fallback marker of its own, so a request carries only the markers the caller placed, unless it sets `floatingCacheMarker: true`, when the native tool loop's later requests add the floating marker, as the next paragraph says. Called directly, `NativeFormatter` and `AnthropicXmlFormatter` keep the markers of a `systemPrompt` block array. Through `Membrane`, whose request's `system` is a string, a `cm-owned` caller marks its system prompt in a `beforeRequest` hook. The hook adds `cache_control` to a block of the provider request's `system`, and where that is a string, the hook first turns it into `[{ type: 'text', text }]`, since a string can't carry a marker. That marker counts toward the four, and a fifth is refused. A formatter's optional `cacheMarkersApplied` describes its build-time count. Membrane's reported request count is reconciled with its final marker policy.

For `cacheMarkers: 'membrane-system'`, Membrane applies the complete-request clamp after hooks, retaining the deepest permitted markers, and native streaming spends only the remaining budget on floating tool-loop markers, withholding them across prefix-rewriting normalization repairs. For `cacheMarkers: 'cm-owned'`, it rejects an excess budget rather than clamping it. The floating marker is off unless the caller sets `floatingCacheMarker: true` (on the request, or through `defaultFloatingCacheMarker`). Then, on the native tool loop's later requests, it places the floating marker after the `beforeRequest` hook and after that check, so a marker the hook adds counts toward the four, and the hook sees the request without the float, where under `membrane-system` it sees any float membrane placed. When the caller's markers occupy all four slots and the adapter membrane is given declares `sendsCacheMarkersOn`, the float takes the earliest message marker's slot, since within one tool loop membrane changes no message content before the turn's opening, so that marker's content lies inside the newest marker's prefix, though its block no longer carries `cache_control` on the wire. Through an adapter that doesn't declare it, such as a decorator that doesn't forward it, membrane takes no caller's marker, since it can't tell whether the float would be sent, and withholds the float with a warning, which names the missing declaration when a caller's message marker was there to take. It never takes a system or tools marker, which may serve a prefix other requests share, so a request whose four markers all sit there gets no float. As under `membrane-system`, the float is withheld across prefix-rewriting normalization repairs and when `floatingCacheMarker` is false. Under either policy a longer TTL may not follow a shorter one (a marker with no `ttl` counts as 5m), so each float goes at 1h only when the request's `cacheTtl` is 1h and every marker before it is 1h, otherwise at 5m, and none is placed where a 1h marker after it would then follow a 5m one. The float reads the markers the request carries when it is placed: under `cm-owned` after the hook, under `membrane-system` before it, where the hook is handed the float and owns the order of what it returns. Through an adapter whose `sendsCacheMarkersOn` leaves out a block's type, as `OpenRouterAdapter`'s `['text']` leaves out tool results, images and audio, membrane floats no marker onto that block and takes no caller's marker for one; so through OpenRouter a tool loop's newest round, a tool result, gets no float, and only the message before the round's calling turn can, when it ends in text.

Standalone `NativeFormatter.buildMessages()` checks its complete built budget by default. `BuildOptions.deferCacheBudgetCheck: true` explicitly delegates that check to a later complete-request boundary, as Membrane does; CM-owned builds still assert their budget. Thus native Membrane calls share the final clamp policy while standalone callers keep a usable fail-loud boundary. Native stream and yielding paths that formerly used the legacy builder keep automatic prompt-serialization input in `ProviderRequestOptions.promptMessages`, outside the request and its receipt hash. This preserves opaque normalized-message metadata. The existing complete/XML and configured Responses representations retain their earlier `extra.normalizedMessages` contract.

## Selecting a formatter

### Instance-level selection

```typescript
import { Membrane, AnthropicXmlFormatter } from '@animalabs/membrane';

const membrane = new Membrane(adapter, {
	formatter: new AnthropicXmlFormatter({ toolMode: 'xml' }),
});
```

### Per-call selection

`complete()` and `stream()` accept a formatter override in their second argument:

```typescript
await membrane.stream(request, { formatter: new NativeFormatter() });
```

Yielding calls use the instance formatter and the request's tool-mode choice. The configured Responses formatter remains authoritative when the transport requires Responses input items.

## Creating custom formatters

Custom response parsers receive `parseContentBlocks(content, tools?, context?)`. The optional third argument is `ContentParseContext { visibleText, offset }`: the complete visible response and the current span's start offset, using `String.slice` units. Streaming assembly supplies it when parsing visible text around native thinking blocks, for both final and partial output. Prefix-sensitive or other whole-response-sensitive parsers must use this context rather than treating every span as a new response. Decorators must forward it. An optional parameter keeps existing call signatures valid; it does not make an existing whole-response assumption safe for spans. Literal, span-independent parsing needs no behavioral change. Calls without context keep their whole-response semantics, and the existing tool-schema argument remains second.

Implement `PrefillFormatter` and declare both carrier flags as booleans. Missing declarations in JavaScript produce an explicit diagnostic; absence does not silently select XML. `usesPrefill` describes parser seeding, not an exemption from a transport's prefill restriction.

```typescript
import type {
	BuildOptions, BuildResult, ContentBlock, ContentParseContext, NormalizedMessage,
	PrefillFormatter, StreamParser, ToolCall, ToolDefinition, ToolResult,
} from '@animalabs/membrane';

// Your representation's request encoding and incremental parser.
declare function encode(messages: NormalizedMessage[], options: BuildOptions): BuildResult;
declare function createParser(): StreamParser;

class CustomFormatter implements PrefillFormatter {
	readonly name = 'custom';
	readonly usesPrefill = true;
	readonly supportsNativeTools = false;
	readonly supportsXmlTools = true;

	buildMessages(messages: NormalizedMessage[], options: BuildOptions): BuildResult {
		// Encode the selected carrier, preserving caller fields and ownership.
		return encode(messages, options);
	}

	createStreamParser(): StreamParser {
		return createParser();
	}

	parseToolCalls(_content: string, _tools?: ToolDefinition[]): ToolCall[] { return []; }
	hasToolUse(_content: string): boolean { return false; }
	parseContentBlocks(content: string, _tools?: ToolDefinition[], _context?: ContentParseContext): ContentBlock[] {
		// Literal passthrough preserves span semantics. Prefix-sensitive parsing uses context.
		return [{ type: 'text', text: content }];
	}
	formatToolResults(results: ToolResult[]): string { return JSON.stringify(results); }
}
```

The unmerged PR's former `buildsAssistantMessagePrefill` flag is replaced by the actual native/XML carrier declarations. A formatter may manufacture no prefill while the caller's history still ends with assistant; conversely a prompt adapter may turn an assistant envelope into ordinary prompt text. Final transport checks and XML-runner context handle those separate cases.
