import type { ContentBlock } from '../types/index.js';

/**
 * Anthropic validates a thinking block's signature against its text, so a
 * signature on text whose internal whitespace differs fails when the history
 * is sent back.
 */
export function sameThinkingText(left: string, right: string): boolean {
  if (left === right) return left !== '';
  if (left === '' || right === '') return false;
  const normalized = (text: string) => text.replace(/<\/?(antml:)?thinking>/g, '').trim();
  const normalizedLeft = normalized(left);
  if (normalizedLeft === '') return false;
  return normalizedLeft === normalized(right);
}

export function findSpanningProviderRun(
  providerThinking: Array<{ thinking?: string; signature?: string }>,
  pairedProviderBlocks: ReadonlySet<number>,
  parsedText: string
): number[] | undefined {
  for (let start = 0; start < providerThinking.length; start++) {
    if (pairedProviderBlocks.has(start)) continue;
    const firstFragment = providerThinking[start]!.thinking ?? '';
    let verbatimJoin = firstFragment;
    let trimmedJoin = firstFragment;
    const run = [start];
    for (let next = start + 1; next < providerThinking.length; next++) {
      if (pairedProviderBlocks.has(next)) break;
      const fragment = providerThinking[next]!.thinking ?? '';
      verbatimJoin += fragment;
      trimmedJoin = trimmedJoin.trimEnd() + fragment;
      run.push(next);
      if (sameThinkingText(verbatimJoin, parsedText) || sameThinkingText(trimmedJoin, parsedText)) {
        return [...run];
      }
    }
  }
  return undefined;
}

/**
 * Whether the API rejects thinking beside an assistant prefill is model
 * dependent: `claude-haiku-4-5-20251001` accepts an assistant prefill with
 * `thinking: {type: 'enabled'}` (and answers with no thinking block), while
 * `claude-sonnet-4-6` refuses assistant prefill outright with a 400, "This
 * model does not support assistant message prefill."
 */
export function stripThinkingForPrefill<T extends { thinking?: unknown; extra?: unknown }>(
  providerRequest: T
): T {
  delete providerRequest.thinking;
  const extra = providerRequest.extra;
  if (extra && typeof extra === 'object') {
    delete (extra as Record<string, unknown>).thinking;
  }
  return providerRequest;
}

/**
 * Anthropic's API refuses a thinking block with no signature
 * (antra-tess/membrane#191), and refuses another provider's reasoning, such as
 * Gemini's thought parts, under any signature it could be given. A
 * signature-only block, with empty thinking and a signature, is Anthropic's
 * own.
 */
export function isUnsignedThinking(block: unknown): boolean {
  const value = block as { type?: unknown; signature?: unknown } | null | undefined;
  return value?.type === 'thinking' && !value.signature;
}

/**
 * Whether a `redacted_thinking` block carries a sign that OpenAI made it.
 * Anthropic refuses reasoning it didn't encrypt (antra-tess/membrane#193). The
 * Responses adapter puts `rawItem` and `outputIndex` on every one it makes, and
 * `itemId` where the item has an id; Anthropic's has none of them. Any one is
 * enough, since an application that edits a turn may have to remove `rawItem`.
 * A block with none can still be OpenAI's, so its absence says nothing.
 */
export function isOpenAIRedactedThinking(block: unknown): boolean {
  const value = block as { type?: unknown; rawItem?: { type?: unknown } | null; itemId?: unknown; outputIndex?: unknown } | null | undefined;
  return value?.type === 'redacted_thinking' && (
    value.rawItem?.type === 'reasoning'
    || value.rawItem?.type === 'compaction'
    || typeof value.itemId === 'string'
    || typeof value.outputIndex === 'number'
  );
}

export function thinkingCarrierKey(block: ContentBlock): string {
  if (block.type === 'thinking') {
    const { thinking, signature } = block as { thinking?: string; signature?: string };
    return `thinking\u0000${thinking ?? ''}\u0000${signature ?? ''}`;
  }
  if (block.type === 'redacted_thinking') {
    return `redacted\u0000${(block as unknown as { data?: string }).data ?? ''}`;
  }
  return `other\u0000${JSON.stringify(block)}`;
}
