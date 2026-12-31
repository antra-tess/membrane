- `AnthropicAdapter` takes `onRateLimitHeaders`, called with
  `{ model, status, headers }` for every HTTP response to a `complete`, `stream`
  or cache-keepalive request, errors, retries and a 401 answered by a credential
  refresh included. `headers` holds the response's `anthropic-ratelimit-*` and
  `retry-after` headers and no others. What the callback throws or rejects with
  is ignored. The report's type is exported as `RateLimitHeadersReport`.
- A credential resolver can return a `tag` beside its `token`, a name of the
  application's own that is never sent to the provider. `AnthropicAdapter`
  passes it to `onRateLimitHeaders` as `credentialTag`, for each request the
  tag of the credential it was sent with, so an answer to a token since
  replaced can be told apart.
