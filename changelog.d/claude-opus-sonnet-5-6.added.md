- Claude Opus 5.6 and Claude Sonnet 5.6 (`claude-opus-5-6`, `claude-sonnet-5-6`):
  default pricing for Opus 5.6 at $4 input, $20 output, $5 and $8 for 5-minute and
  1-hour cache writes and $0.20 for a cache read per million tokens, where it was
  priced at Opus 5's row, and for Sonnet 5.6 cache reads at $0.10, where it took
  Sonnet 5's $0.20; a 1,000,000-token window and 128,000 tokens of output from
  `getDefaultModelLimits`, where each had none; and `temperature`, `top_p` and
  `top_k` left out of their requests, which Anthropic documents a 400 for.
  `ANTHROPIC_PRICING_LAST_VERIFIED` is now `2026-12-25`.
