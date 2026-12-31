- **Code that switches exhaustively over `NormalizeEvent`:** the union gains
  `orphan_tool_result_dropped`, reported for each tool output that
  `OpenAIResponsesFormatter` leaves out because its call isn't in the input.
  **Who needs to act:** code with a `switch` that must cover every kind, or a
  `Record<NormalizeEvent['kind'], …>`, which no longer typechecks.
  **Migration:** add a case (or key) for the new kind, or give the `switch` a
  `default:`. **Unchanged:** every existing kind and its fields, and code that
  checks for single kinds. agent-framework, context-manager and connectome-host
  have no such code, so none of them needs a new minimum version.
