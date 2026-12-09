- `ToolDefinition.eagerInputStreaming`: a tool that sets it is sent in native
  tool mode with Anthropic's per-tool `eager_input_streaming: true`
  (fine-grained tool streaming), so with `emitToolInputDeltas` its argument
  fragments arrive as the model writes them instead of one finished parameter
  at a time. Off unless a tool asks; tools defined mid-conversation
  (`defineTools`) are sent without it.
- The Bedrock adapter reports a tool call's argument fragments
  (`onToolInputDelta`), so `emitToolInputDeltas` streams them there as it
  does with the Anthropic adapter.
