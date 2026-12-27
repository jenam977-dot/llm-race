# LLM Race

Race one prompt across all your OpenAI-compatible LLM providers at the same
time. See who answers first, who is fastest overall, and what each answer
costs.

Built for people juggling free tiers: Groq, Gemini, OpenRouter, Cerebras,
SambaNova, DeepSeek, Mistral, Together, OpenAI — or your own gateway.

## Install

```bash
pip install llm-provider-race
# or without a permanent install: pipx run --spec llm-provider-race llm-race --help
```

Zero dependencies. Python 3.10+ (TOML config needs 3.11+).

## Use

Set whichever keys you have — providers are auto-detected from the
environment. Keys are read from env vars only and never printed.

```bash
export GROQ_API_KEY=...
export GEMINI_API_KEY=...
llm-race "Explain black holes in two lines"
```

Illustrative sample output (numbers depend on your providers and network):

```text
#  provider  model                    status  ttft_ms  total_ms  tok/s  tokens  cost_usd
-  --------  -----------------------  ------  -------  --------  -----  ------  --------
1  groq      llama-3.3-70b-versatile  ok          210       940   54.3  12+51        -
2  gemini    gemini-2.0-flash         ok          480     1,610   31.7  12+51~       -
```

`~` means token counts were estimated (provider sent no usage).

More:

```bash
llm-race --show-output "Write a haiku about rain"
llm-race --format json "ping"            # table | json | markdown
llm-race --only groq,gemini "ping"
llm-race --provider mine=https://llm.example.com/v1:auto "ping"
llm-race --config examples/providers.toml --prompt-file prompt.txt
```

## Cost

Add prices (USD per 1M tokens; free tier = `0`) in a config file — see
[examples/providers.toml](examples/providers.toml). Without prices, cost
shows `-`. LLM Race never invents a price.

## What it measures

- **ttft_ms** — time to first token (streaming)
- **total_ms** — full answer time
- **tok/s** — completion tokens per second
- **tokens** — prompt+completion, from provider usage when available
- **cost_usd** — only when you configure prices
- Failures are classified: `auth`, `rate_limit`, `server`, `client`,
  `network`, `timeout`, `bad_response` — a dead free key shows up as a row,
  not a crash.

Exit codes: `0` at least one provider answered, `1` all failed,
`2` config/usage error. CI-friendly.

## Safety

- API keys come from environment variables only (`api_key_env` in config;
  inline `api_key` in config is rejected).
- Keys are never printed, logged, or included in JSON output.
- One prompt is sent to every provider you configure — don't race secrets.

## Family

- [LLM Gateway Doctor](https://github.com/jenam977-dot/llm-gateway-doctor) — is my gateway down, or just the model?
- [Free API Doctor](https://github.com/jenam977-dot/free-api-doctor) — which of my free keys still work?
- [PR Radar](https://github.com/jenam977-dot/pr-radar) — track all your open PRs.

## Contributing

Issues and pull requests are welcome. Please include a minimal reproduction
(input file or scenario) for bugs, and a failing test for behaviour changes.

```bash
pip install -e . pytest
python -m pytest -q
```

Keep changes small and deterministic: no network calls in tests, no new
runtime dependencies without discussion, and never print secret values in
reports or test output.

## License

MIT
