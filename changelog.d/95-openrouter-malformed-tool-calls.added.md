- `ProviderResponse.skippedToolCalls` and a `tool_calls_skipped` member of
  `ResponseAnomaly` (exported as `ToolCallsSkippedAnomaly`): `details.anomalies`
  records the round, count, `providerStopReason` and model of skipped tool
  calls, so a host can retry or re-prompt. `ResponseAnomaly` is now a union, so
  code that reads `treatedAsToolUse` needs to narrow on `kind` first.
