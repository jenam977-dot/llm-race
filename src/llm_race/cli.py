"""CLI for LLM Race."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import ConfigError, Provider, Result, detect_providers, load_config, parse_provider_spec, race


def _fmt_ms(v: float | None) -> str:
    return f"{v:,.0f}" if v is not None else "-"


def render_table(results: list[Result], show_output: bool = False) -> str:
    rows = [["#", "provider", "model", "status", "ttft_ms", "total_ms", "tok/s", "tokens", "cost_usd"]]
    for i, r in enumerate(results, 1):
        rows.append([
            str(i), r.provider, r.model,
            "ok" if r.ok else r.error_class,
            _fmt_ms(r.ttft_ms), _fmt_ms(r.total_ms),
            f"{r.tokens_per_sec:.1f}" if r.tokens_per_sec else "-",
            f"{r.prompt_tokens or '-'}+{r.completion_tokens or '-'}" + ("~" if r.tokens_estimated and r.ok else ""),
            f"{r.cost_usd:.6f}" if r.cost_usd is not None else "-",
        ])
    widths = [max(len(row[c]) for row in rows) for c in range(len(rows[0]))]
    lines = ["  ".join(row[c].ljust(widths[c]) for c in range(len(row))) for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if show_output:
        for r in results:
            if r.ok:
                lines += ["", f"--- {r.provider} ({r.model}) ---", r.output]
    return "\n".join(lines)


def render_markdown(results: list[Result], show_output: bool = False) -> str:
    lines = ["| # | provider | model | status | ttft_ms | total_ms | tok/s | cost_usd |",
             "|---|---|---|---|---:|---:|---:|---:|"]
    for i, r in enumerate(results, 1):
        tps = f"{r.tokens_per_sec:.1f}" if r.tokens_per_sec else "-"
        cost = f"{r.cost_usd:.6f}" if r.cost_usd is not None else "-"
        lines.append(f"| {i} | {r.provider} | {r.model} | {'ok' if r.ok else r.error_class} | {_fmt_ms(r.ttft_ms)} | {_fmt_ms(r.total_ms)} | {tps} | {cost} |")
    if show_output:
        for r in results:
            if r.ok:
                lines += ["", f"### {r.provider} ({r.model})", "", r.output]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-race",
                                description="Race one prompt across OpenAI-compatible providers; rank by speed and cost.")
    p.add_argument("prompt", nargs="?", help="prompt to send to every provider")
    p.add_argument("--prompt-file", help="read prompt from file")
    p.add_argument("--provider", action="append", default=[],
                   help="name=base_url:model (repeatable; key from <NAME>_API_KEY)")
    p.add_argument("--config", help="TOML/JSON config with [[providers]]")
    p.add_argument("--only", help="comma-separated provider names to keep")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--no-stream", action="store_true", help="disable streaming (no TTFT)")
    p.add_argument("--show-output", action="store_true")
    p.add_argument("--format", choices=["table", "json", "markdown"], default="table")
    p.add_argument("--version", action="version", version=f"llm-race {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not prompt:
        print("error: give a prompt or --prompt-file", file=sys.stderr)
        return 2
    try:
        providers: list[Provider] = []
        if args.config:
            providers += load_config(args.config)
        providers += [parse_provider_spec(s) for s in args.provider]
        if not providers:
            providers = detect_providers()
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.only:
        keep = {n.strip() for n in args.only.split(",")}
        providers = [p for p in providers if p.name in keep]
    if not providers:
        print("error: no providers. Set a provider API key env var "
              "(e.g. GROQ_API_KEY), use --provider, or --config.", file=sys.stderr)
        return 2
    results = race(providers, prompt, args.max_tokens, args.timeout, stream=not args.no_stream)
    if args.format == "json":
        print(json.dumps([r.to_dict(args.show_output) for r in results], indent=2))
    elif args.format == "markdown":
        print(render_markdown(results, args.show_output))
    else:
        print(render_table(results, args.show_output))
    return 0 if any(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
