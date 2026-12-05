- An OpenAI Responses API failure with the structured error code
  `cyber_policy` is now typed `safety`, not retryable, with
  `providerErrorCode: 'cyber_policy'`. This covers a `response.failed` event,
  an `error` event (code at the top level or on its nested `error`), and a
  non-streaming HTTP 200 body with that `error`. An HTTP 400 carrying the
  code is still `invalid_request` (code kept). The check is in the stream-error
  helper the OpenAI-style adapters share, so the same code on their error
  frames is typed the same way. Before, `providerErrorCode` was already
  `cyber_policy`, but the type was the generic `unknown`, which did not mark
  it as a policy block. Only the `code` field counts, matched
  exactly (a padded code does not count). The same text
  in a message, or in a `type` field, changes nothing. Refusal content parts
  and `incomplete_details.reason: content_filter` are still a
  `stopReason: 'refusal'` response, not an error.
