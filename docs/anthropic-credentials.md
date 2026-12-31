# Rotating Anthropic bearer credentials

Long-running applications can supply a resolver instead of a token captured at
startup. `credentials` uses the same contract as the Responses adapter:

```typescript
const adapter = new AnthropicAdapter({
  credentials: async ({ forceRefresh, signal }) => {
    const token = await applicationAuth.getToken({ forceRefresh, signal });
    return { token };
  },
});
```

For callers that only need a bearer token, `authToken` also accepts a callback:

```typescript
const adapter = new AnthropicAdapter({
  authToken: ({ forceRefresh, signal }) => applicationAuth.getToken({ forceRefresh, signal }),
});
```

A zero-argument synchronous or asynchronous callback works too. `credentials`
takes precedence if both options are supplied. Static strings, explicit null,
and existing environment-based authentication retain their existing behavior;
a static environment token cannot refresh itself. Applications must opt in and
supply a credential source that can actually read or refresh a newer token.

If the application can replace the token while a call runs, return a `tag` with
it to tell whose quota an `onRateLimitHeaders` report shows:

```typescript
const adapter = new AnthropicAdapter({
  credentials: () => ({ token: current.token, tag: current.accountName }),
  onRateLimitHeaders: ({ headers, credentialTag }) => {
    if (credentialTag === current.accountName) showQuota(headers);
  },
});
```

Read the token and its tag together, with no `await` between them. The report
carries the tag of the credential its own request was sent with, so a 401 and
the resend after it can carry different ones. The tag isn't sent to the provider,
and it shouldn't hold a secret. An `authToken` callback returns only a token, so its
reports carry no tag.

Each SDK operation gets an isolated client with Membrane's shared resolver
seam at its HTTP boundary. It resolves for
each network attempt, including cache-keepalive replay, refreshes once after an
HTTP 401, and never replays an accepted stream in response to an in-stream auth
error. The refresh bound is per SDK fetch attempt. The SDK makes one attempt for
each request a call makes, since membrane is the one layer that retries those.
The refresh's resend is part of that attempt, `retry: false` included. A 401
that still fails after the refresh, with `x-should-retry: true`, is retried
under membrane's `retry` config as a new attempt, with a refresh of its own,
unless the call passes `retry: false`. A cache-keepalive replay is one SDK attempt too, its refresh's resend included. Resolver failures are
separate: they abort that SDK operation before connection retries can run and
surface the original MembraneError (or an auth error for an untyped failure),
unless the caller's signal has fired by the time the error is handled, which
ends the call as an abort.
Empty/non-string tokens fail the same way, before HTTP. The SDK request signal also
bounds waiting on the resolver. Refresh serialization and OAuth exchanges remain
application responsibilities.

Resolver mode always uses bearer auth. It removes API-key headers, including
ones supplied in environment/default/dynamic/resolver headers, and prevents a
stale Authorization header from overriding the resolved token. Ordinary beta
flags and dynamic request headers retain their existing behavior. Keepalive
replays resolve a current token while retaining their existing unstamped
telemetry behavior.

No Anthropic credential file is read by Membrane. This API fixes the frozen
credential limitation reported in issue #69; hosts still need to supply a live
resolver rather than a string captured at startup.

Co-authored by GPT-6 via OpenAI Codex.
