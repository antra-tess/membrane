- An OpenAI failure with one of the structured policy codes `cyber_policy`,
  `bio_policy` or `misalignment_policy_violation` in its error object's own
  `code` (matched exactly; not its `type` or message) is now typed `safety`,
  not retryable, with the code kept in `providerErrorCode`. This covers an
  HTTP 400 body (or a 403 for `misalignment_policy_violation`), which keeps
  its `httpStatus`, and any in-band failure: a Responses `response.failed` or
  `error` event, a Chat Completions or OpenRouter stream frame, a
  non-streaming 200 body, and an upstream body OpenRouter wraps in
  `error.metadata.raw`. An HTTP 429, 5xx or other status carrying one of
  these codes keeps the type its status gives. Before, the HTTP 400 took
  its type from the message (`auth`, `context_length` or `invalid_request`)
  and the 403 was `auth`; an in-band failure took whatever
  its status, `type` or message suggested (`unknown`, `auth`,
  `invalid_request`, or a retryable `rate_limit` or `server`). The Anthropic
  adapter's `x-should-retry: true` override still makes any error it returns
  retryable, `safety` included.
- In-band policy failures that were retried as `rate_limit` or `server` are
  no longer retried.
- A Responses `error` event's root retry fields (`retry_after_ms`,
  `retry_after`, `retryAfter`, and on an event with no nested `error` also
  `retryAfterMs`, `retryDelay` and `retry_delay`) and its `details` are now
  read, so the error carries the stated delay. A nested `error` object's own
  delay fields and `details` come first, so a root delay applies only where
  the nested object has none. When the nested `error` is an object with no
  text of its own (`message`, `Message` or `detail`), the event's root
  `message` describes and types the error.
- A Responses `error` event whose `error` is `""`, `0` or `false` now
  surfaces as its own error, read from its root `code` and `message`. Before,
  it was skipped: the stream went on, so a later `response.completed` made it
  succeed, and a stream that then ended was reported as a retryable
  `network` "connection dropped". An `error` of `true`, `1` or whitespace is
  likewise read from the root `code` and `message` now, not from that value.
- **Consumers:** membrane now emits the `safety` error type itself (until now
  only `safetyError()` could make one, and nothing called it), so `safety`
  arms in error handling become live for these provider failures.
