import { authError } from '../types/index.js';
import { failedElsewhere } from '../types/errors.js';

/** Credential acquisition stays with the application; transports resolve per attempt. */
export interface ResolvedCredential {
  token: string;
  /** Headers tied to this token, e.g. ChatGPT-Account-Id. Returned atomically. */
  headers?: Record<string, string>;
  /** A name of the application's own for this credential, never sent to the
   *  provider. AnthropicAdapter's onRateLimitHeaders reports it back as
   *  `credentialTag`. Don't put the token or anything secret in it. */
  tag?: string;
}

export interface CredentialContext {
  /** False for the first attempt; true for the single retry after HTTP 401. */
  forceRefresh: boolean;
  /** The request's combined cancellation/deadline signal. */
  signal?: AbortSignal;
}

export type CredentialResolver = (
  context: CredentialContext,
) => ResolvedCredential | Promise<ResolvedCredential>;

export async function fetchWithCredentials(
  input: string | URL | Request,
  init: RequestInit,
  credentials: CredentialResolver | ResolvedCredential,
  send: (input: string | URL | Request, init?: RequestInit) => Promise<Response> = fetch,
): Promise<Response> {
  const signal = init.signal ?? undefined;
  for (const forceRefresh of [false, true]) {
    let headers: Headers;
    try {
      signal?.throwIfAborted();
      const credential = typeof credentials === 'function'
        ? await resolveWithSignal(credentials, forceRefresh, signal)
        : credentials;
      signal?.throwIfAborted();
      validateCredential(credential);
      headers = new Headers(init.headers);
      for (const [key, value] of Object.entries(credential.headers ?? {})) headers.set(key, value);
      if (typeof credentials === 'function' || !headers.has('Authorization')) {
        headers.set('Authorization', `Bearer ${credential.token}`);
      }
    } catch (error) {
      throw failedElsewhere(error);
    }
    const response = await send(input, { ...init, headers });
    if (response.status !== 401 || typeof credentials !== 'function' || forceRefresh) return response;
    void response.body?.cancel().catch(() => {});
  }
  throw new Error('Unreachable credential retry state');
}

async function resolveWithSignal(
  resolver: CredentialResolver,
  forceRefresh: boolean,
  signal?: AbortSignal,
) {
  if (!signal) return resolver({ forceRefresh });
  signal.throwIfAborted();
  let onAbort: () => void = () => {};
  const aborted = new Promise<never>((_, reject) => {
    onAbort = () => reject(signal.reason);
    signal.addEventListener('abort', onAbort, { once: true });
  });
  try {
    return await Promise.race([Promise.resolve().then(() => {
      signal.throwIfAborted();
      return resolver({ forceRefresh, signal });
    }), aborted]);
  } finally {
    signal.removeEventListener('abort', onAbort);
  }
}

export function validateCredential(credential: ResolvedCredential): void {
  if (!credential || typeof credential.token !== 'string' || credential.token.trim().length === 0) {
    throw authError('Credential resolver must return a non-empty string token');
  }
}
