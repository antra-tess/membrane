- `OpenAIResponsesFormatter` leaves out a tool output whose call isn't in the
  input, converted from a `tool_result` or carried as a native item
  (`rawItem`, `openaiResponsesItems`). OpenAI's Codex backend, reached through
  a ChatGPT subscription, refuses such a `function_call_output` ("No tool call
  found for function call output with call_id …"), so the whole request failed
  there, as when a context window had cut the call. An output past the number
  of calls that carry its id is left out too, so no call gets a second one.
  - Each output left out is reported: its message counts as altered in the
    round report, and `hooks.onNormalize` hears one of two new
    `NormalizeEvent` kinds, `orphan_tool_result_dropped` (no such call) or
    `stray_tool_result_dropped` (already answered). A TypeScript `switch` that
    must cover every kind needs both added.
  - `OpenAIResponsesAPIAdapter` in subscription mode does the same for messages
    a host hands it in normalized form, and reports each output through
    `onContentAltered`. With an API key, the adapter still sends the native
    input it is handed as given.
  - A stored history that held such an output sends a different prefix after
    the upgrade, so its first request misses the prompt cache from there on.
  - Unchanged: `NativeFormatter` and `AnthropicXmlFormatter` send such results
    as before, and a call without a result still goes out on Responses.
