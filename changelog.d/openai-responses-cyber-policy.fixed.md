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
  in-band failure was the generic `unknown`, or a retryable `rate_limit` or
  `server` when it carried a status (such as `status: 429`) or a `type` (such
  as `server_error`) pointing that way; none of these marked it as a policy
  block, and the in-band ones are no longer retried. An HTTP 429, 5xx or
  other status carrying one of these codes keeps the type its status gives. The shared error builder now also reads
  `retryAfterMs`, `retryDelay` and `retry_delay` on a body's error object.
  This applies to every error it builds, for any provider and any type, not
  only policy ones: an HTTP 429 body with `error.retryAfterMs: 90000` now
  carries a 90-second delay where it carried none, so it exceeds the default
  60-second stated-wait ceiling and ends without a retry. A retry delay is reported only from these
  places: the HTTP `Retry-After` header (which wins over a body delay); on the
  error object, `retry_after_ms`, `retryAfterMs`, `retry_after`, `retryAfter`,
  `retryDelay`, `retry_delay` or a `details[].retryDelay`; at the root beside
  a nested `error`, only `retry_after_ms`, `retry_after` and `retryAfter`,
  plus a root `details[].retryDelay` when the nested `error` has no
  `details`; and
  on a flat Responses `error` event, the same six names at its root. Other
  positions are not read, for example a root `retryAfterMs`, `retryDelay` or
  `retry_delay` beside a nested `error` (a nested `error` here means an object; when `error` is a string or absent, the body itself is the error object, so all six names at its root are read: an HTTP 429 `{"error":"limited","retryAfterMs":90000}` keeps 90000), or any delay inside OpenRouter's
  `metadata.raw`. Separately, as before this change, when none of these
  positions gives a delay and the error is a retryable `rate_limit` or
  `server`, the provider's message is read for the prose "retry after N
  seconds" (Azure OpenAI's wording): a Responses HTTP 429 whose message is
  "Please retry after 6 seconds." carries a 6-second delay. A Responses
  `error` event has a nested error only when its `error` is an object or a
  non-blank string; otherwise (`""`, `true`, `1`) it is read as a flat event,
  root `code` included. Beside a nested error, the event's root `message` is
  kept as well as the retry fields above, so `{"error": {}, "message": "Your
  credit balance is too low"}` is typed `auth`; its root `code` and `type`
  are never used. Only the error
  object's own `code` field counts, matched exactly; the same text in a
  message or a `type` field changes nothing. `invalid_prompt` and
  `content_policy_violation` are not part of this policy-refusal code family
  and keep their existing classification. Refusal content
  parts and `incomplete_details.reason: content_filter` are still a
  `stopReason: 'refusal'` response, not an error.
- **Consumers:** membrane now emits the `safety` error type itself (until now
  only `safetyError()` could make one, and nothing called it), so `safety`
  arms in error handling become live for these provider failures.
