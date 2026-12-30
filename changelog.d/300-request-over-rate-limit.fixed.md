- An HTTP 429 that says, in OpenAI's words, that the request alone is over the
  per-minute token limit is now `context_length`, not retryable, instead of a
  retryable `rate_limit` (#300): "Request too large for <model> … on tokens per
  min (TPM): Limit X, Requested Y. The input or output tokens must be reduced
  in order to run successfully." No wait fixes it, so membrane no longer
  resends it. `httpStatus` stays 429. An ordinary "Rate limit reached" 429 is
  still retried, and so is one `AnthropicAdapter` gets with
  `x-should-retry: true`. The same text in an error inside a stream is typed as
  before. A custom adapter gets this from `errorFromHttpResponse`, or by passing
  the new `overLimitIsFinal` to `errorFromProviderStatus`.
