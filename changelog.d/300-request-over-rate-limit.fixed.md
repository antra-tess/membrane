- A 429 that says the request itself is too large for the rate limit is now
  typed `context_length`, not retryable, instead of a retryable `rate_limit`
  (#300). This is OpenAI's "Request too large for <model> … on tokens per min
  (TPM): Limit X, Requested Y. The input or output tokens must be reduced in
  order to run successfully." No wait fixes it, so membrane no longer resends
  it. The same text in a stream, inside OpenRouter's wrapper, or on an error
  with no status is typed the same way. `httpStatus` stays 429 when the
  provider sent a status or a rate-limit code. An ordinary "Rate limit reached"
  429 is still retried.
