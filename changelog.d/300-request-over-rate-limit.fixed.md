- A 429 in OpenAI's words for a request larger than the rate limit itself is
  now typed `context_length`, not retryable, instead of a retryable
  `rate_limit` (#300): "Request too large for <model> … on tokens per min
  (TPM): Limit X, Requested Y. The input or output tokens must be reduced in
  order to run successfully." Either sentence is enough. No wait fixes it, so
  membrane no longer resends it. The same text in a stream, inside
  OpenRouter's wrapper, or on an error with no status is typed the same way.
  `httpStatus` is what it was. An ordinary "Rate limit reached" 429 is still
  retried.
- A Bedrock stream error, or an Anthropic one of a type membrane doesn't know,
  is read for a context overflow or an account refusal only in the provider's
  own message, as other errors are. Text echoed from the request elsewhere in
  the event could match before. Such an Anthropic error now keeps its
  `providerErrorCode` and any stated wait.
