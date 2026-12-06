- An OpenAI failure with one of the structured policy codes `cyber_policy`,
  `bio_policy` or `misalignment_policy_violation` is now typed `safety`, not
  retryable, with the code kept in `providerErrorCode`. This covers the body
  of an HTTP 400 (or a 403 for `misalignment_policy_violation`), which keeps
  its `httpStatus`, as well as a
  `response.failed` event, an `error` event (code at the top level or on its
  nested `error`), and a non-streaming HTTP 200 body with that `error`. The
  check sits in the error builder that both the HTTP and the in-band paths
  share, so the Chat Completions and OpenRouter adapters type these codes the
  same way, including an upstream body OpenRouter wraps in
  `error.metadata.raw`. Before, a 400 was `invalid_request`, a 403 was `auth`, and an
  in-band failure was the generic `unknown`, none of which marked it as a
  policy block. An HTTP 429, 5xx or other status carrying one of these codes
  keeps the type its status gives. A retry delay is reported only from these
  places: the HTTP `Retry-After` header (which wins over a body delay); on the
  error object, `retry_after_ms`, `retryAfterMs`, `retry_after`, `retryAfter`,
  `retryDelay`, `retry_delay` or a `details[].retryDelay`; at the root beside
  a nested `error`, only `retry_after_ms`, `retry_after` and `retryAfter`,
  plus a root `details[].retryDelay` when the nested `error` has no
  `details`; and
  on a flat Responses `error` event, the same six names at its root. Other
  positions are not read, for example a root `retryAfterMs`, `retryDelay` or
  `retry_delay` beside a nested `error`, or any delay inside OpenRouter's
  `metadata.raw`. Only the error
  object's own `code` field counts, matched exactly; the same text in a
  message or a `type` field changes nothing. `invalid_prompt` and
  `content_policy_violation` are not part of this policy-refusal code family
  and keep their existing classification. Refusal content
  parts and `incomplete_details.reason: content_filter` are still a
  `stopReason: 'refusal'` response, not an error.
- **Consumers:** membrane now emits the `safety` error type itself (until now
  only `safetyError()` could make one, and nothing called it), so `safety`
  arms in error handling become live for these provider failures.
