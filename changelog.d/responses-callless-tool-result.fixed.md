- `OpenAIResponsesFormatter` leaves out a function or custom tool output whose
  call isn't in the input, converted from a `tool_result` or carried as a
  native item (`rawItem`, `openaiResponsesItems`). OpenAI's Codex backend,
  reached through a ChatGPT subscription, refuses such a
  `function_call_output` ("No tool call found for function call output with
  call_id …"), so the whole request failed there, as when a context window had
  cut the call.
  - Each output left out is reported: its message counts as altered in the
    round report, and `hooks.onNormalize` hears a new `NormalizeEvent` kind,
    `orphan_tool_result_dropped`.
  - A `cacheBreakpoint` on a message whose output is left out marks the last
    item sent up to the end of that message that isn't marked yet, as for a
    message that sends nothing. If there is none, nothing is marked, and the
    cache receipt has one marker fewer.
  - `OpenAIResponsesAPIAdapter` in subscription mode does the same for messages
    a host hands it in normalized form, and reports each output through
    `onContentAltered`. With an API key, the adapter still sends the native
    input it is handed without this check.
  - With `previous_response_id` or `conversation` in `providerParams`, or an
    `item_reference` in the input, the call may lie outside the input, so every
    output is sent. A `beforeRequest` hook that adds one of these params is too
    late: the output is already left out. A caller that runs the formatter
    itself says so with the new `BuildOptions.continuesEarlierResponse`.
  - An output after a compaction item (`compaction`, `compaction_summary` or
    `context_compaction`) is always sent, since the compacted history may hold
    its call. If the call really is missing, the request may still be refused,
    as before. An output before the first compaction item is checked.
  - A stored history that held such an output sends a different prefix after
    the upgrade, so its first request misses the prompt cache from there on.
  - Unchanged: outputs of other types, outputs without a `call_id`, a second
    output for a call, and a call without a result still go out on Responses.
    `NativeFormatter` and `AnthropicXmlFormatter` send a result without its
    call as before.
