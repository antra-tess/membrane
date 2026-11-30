/**
 * The GPT-6.2, GPT-6.1 and GPT-6 rows, figure by figure, as OpenAI's pricing
 * page read 2026-11-30 (Standard tier, short context) and OpenRouter's list
 * of 2026-11-23 have them. A row that moves fails here with its figure.
 */
import { describe, expect, it } from 'vitest';
import { PRICING_TABLE, getDefaultPricing } from '../../src/registry/default-pricing.js';

const ROWS: Array<[string, number, number, number, number, number]> = [
  // id, input, output, cached input, 30-minute write, 12-hour write
  ['gpt-6.2-astra', 8, 40, 0.40, 10, 20],
  ['gpt-6.2-astra-law', 8, 40, 0.40, 10, 20],
  ['gpt-6.2-astra-healthcare', 8, 40, 0.40, 10, 20],
  ['gpt-6.2-sol', 2, 10, 0.10, 2.5, 5],
  ['gpt-6.2-sol-healthcare', 2, 10, 0.10, 2.5, 5],
  ['gpt-6.1-terra', 1, 5, 0.05, 1.25, 2.5],
  ['gpt-6-luna', 0.10, 0.50, 0.01, 0.125, 0.25],
  ['gpt-6-cyber', 20, 100, 2, 25, 50],
  ['gpt-6-rosalind', 10, 50, 1, 12.5, 25],
];

describe('the GPT-6 rows match OpenAI\'s page', () => {
  for (const [id, input, output, cached, write, write1h] of ROWS) {
    it(`${id}: ${input} / ${output} / ${cached}, writes ${write} / ${write1h}`, () => {
      const row = getDefaultPricing(id);
      expect(row, id).toBeDefined();
      expect(row).toMatchObject({ inputPerMillion: input, outputPerMillion: output, cacheReadPerMillion: cached, cacheWritePerMillion: write, cacheWrite1hPerMillion: write1h });
      // The page's 12-hour write is 2.5x input on every one of these rows, and the 30-minute one 1.25x.
      expect(write).toBeCloseTo(input * 1.25, 12);
      expect(write1h).toBeCloseTo(input * 2.5, 12);
    });
  }

  it('each id has a row of its own, and resolves to it, not to a shorter prefix', () => {
    for (const [id] of ROWS) {
      const own = PRICING_TABLE.find((r) => r.prefix === id);
      expect(own, `${id} has its own row`).toBeDefined();
      expect(getDefaultPricing(id), `${id} resolves to its own row`).toBe(own!.pricing as ReturnType<typeof getDefaultPricing>);
    }
    // The specialized configurations resolve to their own rows, not the flagship's.
    expect(getDefaultPricing('gpt-6.2-astra-law')).not.toBe(getDefaultPricing('gpt-6.2-astra'));
    expect(getDefaultPricing('gpt-6.2-sol-healthcare')).not.toBe(getDefaultPricing('gpt-6.2-sol'));
    // A dated id takes its row.
    expect(getDefaultPricing('gpt-6.2-sol-2026-11-01')).toBe(getDefaultPricing('gpt-6.2-sol'));
  });
});
