- `ToolDefinition.eagerInputStreaming`: with the Anthropic and Bedrock
  adapters, a tool that sets it is sent in native tool mode with Anthropic's
  per-tool `eager_input_streaming: true` (fine-grained tool streaming), so
  with `emitToolInputDeltas` its argument fragments arrive as the model
  writes them instead of one finished parameter at a time. Off unless a tool
  asks. The other adapters build their own tool shape: they send no such
  field and report no fragments. Bedrock leaves it out for Claude Sonnet 4.5,
  which refuses it there. A tool defined mid-conversation
  (`defineTools`) is sent without it.
- The Bedrock adapter reports a `tool_use` block's argument fragments
  (`onToolInputDelta`), so `emitToolInputDeltas` streams them there as it
  does with the Anthropic adapter.
