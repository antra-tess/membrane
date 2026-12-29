import type { ModelPricing } from '../types/provider.js';

export const DEFAULT_PRICING_LAST_VERIFIED = '2026-08-25';

export const GOOGLE_PRICING_LAST_VERIFIED = '2026-10-14';

export const ANTHROPIC_PRICING_LAST_VERIFIED = '2026-12-25';

/**
 * Google states when a rate changes as a date ("through November 30, 2026",
 * then "starting December 1, 2026"), with no time zone. A day in Cloud
 * Billing's reports starts at midnight US and Canadian Pacific Time
 * (https://cloud.google.com/billing/docs/how-to/reports), so each change is
 * taken to start at Pacific midnight, an inference Google doesn't state.
 * Both dates fall in standard time, UTC-8.
 */
const GOOGLE_FROM_2026_12_01 = '2026-12-01T00:00:00-08:00';
const GOOGLE_FROM_2027_01_01 = '2027-01-01T00:00:00-08:00';

interface PricingChange {
  from: string;
  pricing: ModelPricing;
}

interface PricedRow {
  prefix: string;
  pricing: ModelPricing;
  changes?: readonly PricingChange[];
}

interface UnpricedRow {
  prefix: string;
  pricing: null;
}

type PricingRow = PricedRow | UnpricedRow;

const GEMINI_3_8_FLASH: Omit<PricedRow, 'prefix'> = {
  pricing: { inputPerMillion: 0.75, outputPerMillion: 3.75, cacheReadPerMillion: 0.075, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  changes: [
    { from: GOOGLE_FROM_2027_01_01, pricing: { inputPerMillion: 1.50, outputPerMillion: 7.50, cacheReadPerMillion: 0.15, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED } },
  ],
};

const GEMINI_3_6_FLASH: Omit<PricedRow, 'prefix'> = {
  pricing: { inputPerMillion: 0.75, outputPerMillion: 3.75, cacheReadPerMillion: 0.075, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  changes: [
    { from: GOOGLE_FROM_2027_01_01, pricing: { inputPerMillion: 1.50, outputPerMillion: 7.50, cacheReadPerMillion: 0.15, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED } },
  ],
};

export const PRICING_TABLE: readonly PricingRow[] = [
  // Anthropic — https://platform.claude.com/docs/en/about-claude/pricing.
  // `cacheWritePerMillion` is the 5-minute TTL bucket (1.25× input);
  // `cacheWrite1hPerMillion` the 1-hour bucket (2× input), which Anthropic
  // reports separately as `usage.cache_creation.ephemeral_1h_input_tokens`.
  {
    prefix: 'claude-fable-5-2',
    pricing: { inputPerMillion: 8, outputPerMillion: 40, cacheWritePerMillion: 10, cacheWrite1hPerMillion: 16, cacheReadPerMillion: 0.20, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-mythos-5-2',
    pricing: { inputPerMillion: 8, outputPerMillion: 40, cacheWritePerMillion: 10, cacheWrite1hPerMillion: 16, cacheReadPerMillion: 0.20, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-fable-5-1',
    pricing: { inputPerMillion: 10, outputPerMillion: 50, cacheWritePerMillion: 12.50, cacheWrite1hPerMillion: 20, cacheReadPerMillion: 0.25, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-mythos-5-1',
    pricing: { inputPerMillion: 10, outputPerMillion: 50, cacheWritePerMillion: 12.50, cacheWrite1hPerMillion: 20, cacheReadPerMillion: 0.25, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-mythos-5',
    pricing: { inputPerMillion: 10, outputPerMillion: 50, cacheWritePerMillion: 12.50, cacheWrite1hPerMillion: 20, cacheReadPerMillion: 1, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-fable-5',
    pricing: { inputPerMillion: 10, outputPerMillion: 50, cacheWritePerMillion: 12.50, cacheWrite1hPerMillion: 20, cacheReadPerMillion: 1, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-opus-5',
    pricing: { inputPerMillion: 5, outputPerMillion: 25, cacheWritePerMillion: 6.25, cacheWrite1hPerMillion: 10, cacheReadPerMillion: 0.50, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-opus-5-6',
    pricing: { inputPerMillion: 4, outputPerMillion: 20, cacheWritePerMillion: 5, cacheWrite1hPerMillion: 8, cacheReadPerMillion: 0.20, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-opus-5-5',
    pricing: { inputPerMillion: 4, outputPerMillion: 20, cacheWritePerMillion: 5, cacheWrite1hPerMillion: 8, cacheReadPerMillion: 0.20, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-sonnet-5',
    pricing: { inputPerMillion: 2, outputPerMillion: 10, cacheWritePerMillion: 2.50, cacheWrite1hPerMillion: 4, cacheReadPerMillion: 0.20, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-sonnet-5-6',
    pricing: { inputPerMillion: 2, outputPerMillion: 10, cacheWritePerMillion: 2.50, cacheWrite1hPerMillion: 4, cacheReadPerMillion: 0.10, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-sonnet-5-5',
    pricing: { inputPerMillion: 2, outputPerMillion: 10, cacheWritePerMillion: 2.50, cacheWrite1hPerMillion: 4, cacheReadPerMillion: 0.10, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-opus-4-8',
    pricing: { inputPerMillion: 5, outputPerMillion: 25, cacheWritePerMillion: 6.25, cacheWrite1hPerMillion: 10, cacheReadPerMillion: 0.50, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-opus-4-7',
    pricing: { inputPerMillion: 5, outputPerMillion: 25, cacheWritePerMillion: 6.25, cacheWrite1hPerMillion: 10, cacheReadPerMillion: 0.50, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-opus-4-6',
    pricing: { inputPerMillion: 5, outputPerMillion: 25, cacheWritePerMillion: 6.25, cacheWrite1hPerMillion: 10, cacheReadPerMillion: 0.50, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-opus-4-5',
    pricing: { inputPerMillion: 5, outputPerMillion: 25, cacheWritePerMillion: 6.25, cacheWrite1hPerMillion: 10, cacheReadPerMillion: 0.50, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    // Retired except on Bedrock and Google Cloud; also covers Opus 4.1, which
    // is priced identically.
    prefix: 'claude-opus-4',
    pricing: { inputPerMillion: 15, outputPerMillion: 75, cacheWritePerMillion: 18.75, cacheWrite1hPerMillion: 30, cacheReadPerMillion: 1.50, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-sonnet-4-6',
    pricing: { inputPerMillion: 3, outputPerMillion: 15, cacheWritePerMillion: 3.75, cacheWrite1hPerMillion: 6, cacheReadPerMillion: 0.30, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-sonnet-4-5',
    pricing: { inputPerMillion: 3, outputPerMillion: 15, cacheWritePerMillion: 3.75, cacheWrite1hPerMillion: 6, cacheReadPerMillion: 0.30, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    // Retired except on Bedrock and Google Cloud.
    prefix: 'claude-sonnet-4',
    pricing: { inputPerMillion: 3, outputPerMillion: 15, cacheWritePerMillion: 3.75, cacheWrite1hPerMillion: 6, cacheReadPerMillion: 0.30, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    // Prompts up to 100,000 tokens. Over that, Haiku 5.5 costs $0.50 input,
    // $2.50 output, $0.625 for a 5-minute write and $0.05 for a hit, and this
    // table has no field for a prompt-length tier, so a longer prompt is priced
    // low.
    prefix: 'claude-haiku-5-5',
    pricing: { inputPerMillion: 0.10, outputPerMillion: 0.50, cacheWritePerMillion: 0.125, cacheWrite1hPerMillion: 0.2, cacheReadPerMillion: 0.01, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'claude-haiku-4-5',
    pricing: { inputPerMillion: 1, outputPerMillion: 5, cacheWritePerMillion: 1.25, cacheWrite1hPerMillion: 2, cacheReadPerMillion: 0.10, currency: 'USD', asOf: ANTHROPIC_PRICING_LAST_VERIFIED },
  },
  {
    // Retired except on Bedrock and Google Cloud; no longer on the page. The
    // 1-hour rate is the page's figure from the last copy that listed it.
    prefix: 'claude-3-5-haiku',
    pricing: { inputPerMillion: 0.80, outputPerMillion: 4, cacheWritePerMillion: 1, cacheWrite1hPerMillion: 1.6, cacheReadPerMillion: 0.08, currency: 'USD', asOf: '2026-10-19' },
  },
  {
    // Fully retired: the last published rate, not a current one. No 1-hour
    // rate was ever read from the page for it, so none is given here.
    prefix: 'claude-3-5-sonnet',
    pricing: { inputPerMillion: 3, outputPerMillion: 15, cacheWritePerMillion: 3.75, cacheReadPerMillion: 0.30, currency: 'USD', asOf: '2025-07-01' },
  },

  // OpenAI — https://platform.openai.com/docs/pricing (standard tier).
  // "Cached input" is OpenAI's rate for the automatically cached prompt prefix.
  // A write to the cache is a token the API also counts as input, so every row
  // carries a write rate: from GPT-5.6 on 1.25× input for the 30-minute cache
  // and 2.5× input for the 12-hour cache (prompt-caching guide; the Responses
  // API reports the split, carried in cacheCreation1hTokens), and the input
  // rate itself on earlier models and on the specialized models whose page
  // row shows no write price, which charge nothing extra for a write. A row
  // without one would leave written tokens unpriced, since the adapter's
  // cache-inclusive usage takes them out of the input count. The four GPT-5.6
  // and GPT-6 rows are the standard tier under 272K context, as the gpt-5.5
  // and gpt-5.4 rows below; above it OpenAI doubles input and write rates.
  // The GPT-6.2, GPT-6.1 and GPT-6 rows below are OpenAI's pricing page as
  // read 2026-11-30 (developers.openai.com/api/docs/pricing, Standard tier,
  // short context), cross-checked against OpenRouter's model list of
  // 2026-11-23 where it carries the id. Two rows the page lists only in its
  // Batch table, gpt-6.1-terra and gpt-6-luna, take OpenRouter's Standard
  // figures, twice the page's Batch ones, as every other row's are. The
  // 12-hour write is 2.5× input, as the page's column shows. The specialized
  // configurations whose page row carries a write price have it;
  // gpt-6-astra-law has none (below).
  {
    prefix: 'gpt-6.2-astra-law',
    pricing: { inputPerMillion: 8, outputPerMillion: 40, cacheWritePerMillion: 10, cacheWrite1hPerMillion: 20, cacheReadPerMillion: 0.40, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    prefix: 'gpt-6.2-astra-healthcare',
    pricing: { inputPerMillion: 8, outputPerMillion: 40, cacheWritePerMillion: 10, cacheWrite1hPerMillion: 20, cacheReadPerMillion: 0.40, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    prefix: 'gpt-6.2-astra',
    pricing: { inputPerMillion: 8, outputPerMillion: 40, cacheWritePerMillion: 10, cacheWrite1hPerMillion: 20, cacheReadPerMillion: 0.40, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    prefix: 'gpt-6.2-sol-healthcare',
    pricing: { inputPerMillion: 2, outputPerMillion: 10, cacheWritePerMillion: 2.5, cacheWrite1hPerMillion: 5, cacheReadPerMillion: 0.10, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    prefix: 'gpt-6.2-sol',
    pricing: { inputPerMillion: 2, outputPerMillion: 10, cacheWritePerMillion: 2.5, cacheWrite1hPerMillion: 5, cacheReadPerMillion: 0.10, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    prefix: 'gpt-6.1-terra',
    pricing: { inputPerMillion: 1, outputPerMillion: 5, cacheWritePerMillion: 1.25, cacheWrite1hPerMillion: 2.5, cacheReadPerMillion: 0.05, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    prefix: 'gpt-6-luna',
    pricing: { inputPerMillion: 0.10, outputPerMillion: 0.50, cacheWritePerMillion: 0.125, cacheWrite1hPerMillion: 0.25, cacheReadPerMillion: 0.01, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    // Cyber (Trusted Access) configuration of GPT-6; the page's Specialized models table.
    prefix: 'gpt-6-cyber',
    pricing: { inputPerMillion: 20, outputPerMillion: 100, cacheWritePerMillion: 25, cacheWrite1hPerMillion: 50, cacheReadPerMillion: 2, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    // Life-sciences configuration of GPT-6; the page's Specialized models table (promotional at least through 2026-12-31).
    prefix: 'gpt-6-rosalind',
    pricing: { inputPerMillion: 10, outputPerMillion: 50, cacheWritePerMillion: 12.5, cacheWrite1hPerMillion: 25, cacheReadPerMillion: 1, currency: 'USD', asOf: '2026-11-30' },
  },
  {
    // Legal configuration of GPT-6 Astra: the same input and output as
    // gpt-6-astra, no write price on the page, so write = input. Its own row,
    // or the prefix rule prices it by gpt-6-astra's 1.25× write.
    prefix: 'gpt-6-astra-law',
    pricing: { inputPerMillion: 10, outputPerMillion: 50, cacheWritePerMillion: 10, cacheReadPerMillion: 1.00, currency: 'USD', asOf: '2026-11-22' },
  },
  {
    prefix: 'gpt-6-astra',
    pricing: { inputPerMillion: 10, outputPerMillion: 50, cacheWritePerMillion: 12.5, cacheWrite1hPerMillion: 25, cacheReadPerMillion: 1.00, currency: 'USD', asOf: '2026-09-06' },
  },
  {
    prefix: 'gpt-6.1-sol',
    pricing: { inputPerMillion: 2, outputPerMillion: 10, cacheReadPerMillion: 0.10, currency: 'USD', asOf: '2026-11-09' },
  },
  {
    prefix: 'gpt-5.6-sol',
    pricing: { inputPerMillion: 4, outputPerMillion: 20, cacheWritePerMillion: 5, cacheWrite1hPerMillion: 10, cacheReadPerMillion: 0.40, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5.6-terra',
    pricing: { inputPerMillion: 2, outputPerMillion: 12, cacheWritePerMillion: 2.5, cacheWrite1hPerMillion: 5, cacheReadPerMillion: 0.20, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5.6-luna',
    pricing: { inputPerMillion: 0.20, outputPerMillion: 1.20, cacheWritePerMillion: 0.25, cacheWrite1hPerMillion: 0.50, cacheReadPerMillion: 0.02, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    // Cyber (Trusted Access) configuration of GPT-5.6: the page's "Specialized
    // models" section, short context only (no long-context column), 30-minute
    // write 1.25x and 12-hour write 2.5x input as the GPT-5.6 line.
    prefix: 'gpt-5.6-cyber',
    pricing: { inputPerMillion: 12.5, outputPerMillion: 75, cacheWritePerMillion: 15.625, cacheWrite1hPerMillion: 31.25, cacheReadPerMillion: 1.25, currency: 'USD', asOf: '2026-11-24' },
  },
  // Any other GPT-5.6 id (a bare gpt-5.6, a variant the table has no row for)
  // is unpriced and warns, rather than falling through to the gpt-5 row at a
  // tenth of a 5.6 model's rates and a write rate that isn't 1.25×.
  { prefix: 'gpt-5.6', pricing: null },
  {
    // Under 272K context; the long-context tier costs more and this table has
    // no field for context-dependent rates.
    prefix: 'gpt-5.5',
    pricing: { inputPerMillion: 5, outputPerMillion: 30, cacheWritePerMillion: 5, cacheReadPerMillion: 0.50, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5.4-mini',
    pricing: { inputPerMillion: 0.75, outputPerMillion: 4.50, cacheWritePerMillion: 0.75, cacheReadPerMillion: 0.075, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5.4-nano',
    pricing: { inputPerMillion: 0.20, outputPerMillion: 1.25, cacheWritePerMillion: 0.20, cacheReadPerMillion: 0.02, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    // Under 272K context.
    prefix: 'gpt-5.4',
    pricing: { inputPerMillion: 2.50, outputPerMillion: 15, cacheWritePerMillion: 2.50, cacheReadPerMillion: 0.25, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5.2',
    pricing: { inputPerMillion: 1.75, outputPerMillion: 14, cacheWritePerMillion: 1.75, cacheReadPerMillion: 0.175, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5.1',
    pricing: { inputPerMillion: 1.25, outputPerMillion: 10, cacheWritePerMillion: 1.25, cacheReadPerMillion: 0.125, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5-mini',
    pricing: { inputPerMillion: 0.25, outputPerMillion: 2, cacheWritePerMillion: 0.25, cacheReadPerMillion: 0.025, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5-nano',
    pricing: { inputPerMillion: 0.05, outputPerMillion: 0.40, cacheWritePerMillion: 0.05, cacheReadPerMillion: 0.005, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-5',
    pricing: { inputPerMillion: 1.25, outputPerMillion: 10, cacheWritePerMillion: 1.25, cacheReadPerMillion: 0.125, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-4o-mini',
    pricing: { inputPerMillion: 0.15, outputPerMillion: 0.60, cacheWritePerMillion: 0.15, cacheReadPerMillion: 0.075, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-4o-2024-05-13',
    pricing: { inputPerMillion: 5, outputPerMillion: 15, cacheWritePerMillion: 5, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gpt-4o',
    pricing: { inputPerMillion: 2.50, outputPerMillion: 10, cacheWritePerMillion: 2.50, cacheReadPerMillion: 1.25, currency: 'USD', asOf: DEFAULT_PRICING_LAST_VERIFIED },
  },

  // Google — https://ai.google.dev/gemini-api/docs/pricing (paid tier,
  // Standard), and https://ai.google.dev/gemini-api/docs/deprecations. Google's
  // published output price INCLUDES thinking tokens. Cache rates are the
  // context-caching per-token price and exclude Google's separate per-hour
  // storage charge. Where a model has a >200k-token tier the smaller-prompt
  // rate is used, so a longer prompt is underpriced. Where input costs more
  // for audio, the text rate is used.
  {
    // Google: "Implicit caching only (explicit caching is not supported)", so
    // the context-caching price is what an implicitly cached span costs.
    prefix: 'gemini-4-argon',
    pricing: { inputPerMillion: 2, outputPerMillion: 10, cacheReadPerMillion: 0.10, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
    changes: [
      { from: GOOGLE_FROM_2026_12_01, pricing: { inputPerMillion: 4, outputPerMillion: 20, cacheReadPerMillion: 0.20, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED } },
    ],
  },
  {
    prefix: 'gemini-3.8-flash',
    ...GEMINI_3_8_FLASH,
  },
  {
    // Deprecated: Google routes every request for it to gemini-3.8-flash.
    prefix: 'gemini-3.7-flash',
    ...GEMINI_3_8_FLASH,
  },
  {
    prefix: 'gemini-3.6-flash',
    ...GEMINI_3_6_FLASH,
  },
  {
    // Deprecated: Google routes every request for it to gemini-3.6-flash.
    prefix: 'gemini-3.5-flash',
    ...GEMINI_3_6_FLASH,
  },
  {
    prefix: 'gemini-3.5-flash-lite',
    pricing: { inputPerMillion: 0.30, outputPerMillion: 2.50, cacheReadPerMillion: 0.03, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  },
  {
    // Prompts of 200k tokens or fewer; above that, 4/18 and 0.40 for cache
    // reads. Also covers gemini-3.1-pro-preview-customtools, priced the same.
    prefix: 'gemini-3.1-pro-preview',
    pricing: { inputPerMillion: 2, outputPerMillion: 12, cacheReadPerMillion: 0.20, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gemini-3.1-flash-lite',
    pricing: { inputPerMillion: 0.25, outputPerMillion: 1.50, cacheReadPerMillion: 0.025, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gemini-3-flash-preview',
    pricing: { inputPerMillion: 0.50, outputPerMillion: 3, cacheReadPerMillion: 0.05, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  },
  {
    // Prompts of 200k tokens or fewer; above that, 2.50/15 and 0.25 for
    // cache reads.
    prefix: 'gemini-2.5-pro',
    pricing: { inputPerMillion: 1.25, outputPerMillion: 10, cacheReadPerMillion: 0.125, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gemini-2.5-flash-lite',
    pricing: { inputPerMillion: 0.10, outputPerMillion: 0.40, cacheReadPerMillion: 0.01, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  },
  {
    prefix: 'gemini-2.5-flash',
    pricing: { inputPerMillion: 0.30, outputPerMillion: 2.50, cacheReadPerMillion: 0.03, currency: 'USD', asOf: GOOGLE_PRICING_LAST_VERIFIED },
  },
  // Ids a text model's row above would otherwise price as text. An image
  // model's output is priced by modality, images far above text, and one
  // output rate can't hold both. A speech model's output is audio, priced at
  // its own rate. The native-audio model is a Live API model, its output
  // priced by modality too.
  { prefix: 'gemini-3.8-flash-tts', pricing: null },
  { prefix: 'gemini-3.8-flash-lite-tts', pricing: null },
  { prefix: 'gemini-3.1-flash-lite-image', pricing: null },
  { prefix: 'gemini-2.5-flash-image', pricing: null },
  { prefix: 'gemini-2.5-flash-preview-tts', pricing: null },
  { prefix: 'gemini-2.5-flash-native-audio', pricing: null },
  { prefix: 'gemini-2.5-pro-preview-tts', pricing: null },
];

/**
 * Whether `prefix` names `modelId`: the id is the prefix, or goes on from it
 * with anything but a digit, unless the prefix itself ends in `-`. So
 * `claude-fable-5` names `claude-fable-5-20260301`, and `claude-fable-5-2`
 * doesn't.
 */
function prefixNames(prefix: string, modelId: string): boolean {
  if (!modelId.startsWith(prefix)) return false;
  return prefix.endsWith('-') || !/^\d/.test(modelId.slice(prefix.length));
}

export function getDefaultPricing(modelId: string, at: number = Date.now()): ModelPricing | undefined {
  let best: PricingRow | undefined;
  for (const row of PRICING_TABLE) {
    if (prefixNames(row.prefix, modelId) && row.prefix.length > (best?.prefix.length ?? 0)) {
      best = row;
    }
  }
  if (best === undefined || best.pricing === null) return undefined;

  let pricing = best.pricing;
  for (const change of best.changes ?? []) {
    if (Date.parse(change.from) <= at) pricing = change.pricing;
  }
  return pricing;
}
