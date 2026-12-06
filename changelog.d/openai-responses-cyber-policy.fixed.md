- An OpenAI failure with one of the structured policy codes `cyber_policy`,
  `bio_policy` or `misalignment_policy_violation` is now typed `safety`, not
  retryable (the Anthropic adapter's existing `x-should-retry: true` override
  still makes any error it returns retryable, `safety` included), with the
  code kept in `providerErrorCode`. This covers the body
  of an HTTP 400 (or a 403 for `misalignment_policy_violation`), which keeps
  its `httpStatus`, as well as a
  `response.failed` event, an `error` event (code at the top level or on its
  nested `error`), and a non-streaming HTTP 200 body with that `error`. The
  check sits in the error builder that both the HTTP and the in-band paths
  share, so the Chat Completions and OpenRouter adapters type these codes the
  same way, including an upstream body OpenRouter wraps in
  `error.metadata.raw`. Before, a 400 was `invalid_request` (or `auth` or
  `context_length` when its message read that way), a 403 was `auth`, and an
  in-band failure was the generic `unknown`, or a retryable `rate_limit` or
  `server` when it carried a status (such as `status: 429`) or a `type` (such
  as `server_error`) pointing that way; none of these marked it as a policy
  block, and the in-band ones are no longer retried. The code wins over the
  message: an in-band `response.failed` with `cyber_policy` and the message
  "Your credit balance is too low" was `auth` and is now `safety`. An HTTP 429, 5xx or
  other status carrying one of these codes keeps the type its status gives. Retry delays on the
  HTTP path are main's, unchanged: the shared error builder reads the same
  body positions in the same order as before this change. A retry delay is
  reported only from these places: the HTTP `Retry-After` header (which wins
  over a body delay), and on the Anthropic adapter also its `retry-after-ms`
  header; in a body, a `details[].retryDelay` on the error object (or at the
  root when the error object has none), then `retry_after_ms`, then
  `retry_after` or `retryAfter`, each on the error object or at the root; and
  on a flat in-band frame (including a flat Responses `error` event, whose
  root fields and `details` are copied onto the rebuilt error object) the six
  names `retry_after_ms`, `retryAfterMs`, `retry_after`, `retryAfter`,
  `retryDelay` and `retry_delay`, where main read no delay from a flat
  Responses `error` event at all. `retryAfterMs`, `retryDelay` and `retry_delay` in an
  HTTP body are not read, as on main: an HTTP 429
  `{"error":{"message":"Please retry after 90 seconds.","retryAfterMs":1000}}`
  carries 90000, from its message. Other positions are not read either, for
  example any delay inside OpenRouter's `metadata.raw`. A Responses `error`
  event with a nested `error` (an object or a non-blank string) forwards only
  `retry_after_ms`, `retry_after`, `retryAfter` and `details` from its root,
  so `{"type":"error","error":"limited","retryAfterMs":90000}` carries no
  delay. Separately, as
  before this change, when none of these
  positions gives a delay and the error is a retryable `rate_limit` or
  `server`, the provider's message is read for the prose "retry after N
  seconds" (Azure OpenAI's wording): a Responses HTTP 429 whose message is
  "Please retry after 6 seconds." carries a 6-second delay. A Responses
  `error` event has a nested error only when its `error` is an object or a
  non-blank string; otherwise (`""`, `true`, `1`) it is read as a flat event,
  root `code` included. Beside a nested error, the event's root `message` is
  kept as well as the retry fields above, so `{"error": {}, "message": "Your
  credit balance is too low"}` is typed `auth` and that text is the error's
  description when the nested error has no message of its own; its root
  `code` and `type` are never used. Only the error
  object's own `code` field counts, matched exactly; the same text in a
  message or a `type` field changes nothing. `invalid_prompt` and
  `content_policy_violation` are not part of this policy-refusal code family
  and keep their existing classification. Refusal content
  parts and `incomplete_details.reason: content_filter` are still a
  `stopReason: 'refusal'` response, not an error.
- **Consumers:** membrane now emits the `safety` error type itself (until now
  only `safetyError()` could make one, and nothing called it), so `safety`
  arms in error handling become live for these provider failures.
