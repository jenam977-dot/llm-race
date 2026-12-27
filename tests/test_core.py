import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_race.cli import main, render_markdown, render_table
from llm_race.core import (
    ConfigError, Provider, classify_error, compute_cost, detect_providers,
    load_config, parse_provider_spec, race_one,
)


def sse_response(parts, usage=None):
    lines = []
    for part in parts:
        lines.append(b"data: " + json.dumps(
            {"choices": [{"delta": {"content": part}}]}).encode() + b"\n")
    if usage:
        lines.append(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n")
    lines.append(b"data: [DONE]\n")
    return iter(lines)


class TestCore(unittest.TestCase):
    def test_detect(self):
        ps = detect_providers({"GROQ_API_KEY": "x", "OPENAI_API_KEY": "y"})
        self.assertEqual({p.name for p in ps}, {"groq", "openai"})

    def test_parse_spec(self):
        p = parse_provider_spec("mine=https://example.com/v1:auto", {"MINE_API_KEY": "k"})
        self.assertEqual((p.base_url, p.model, p.api_key), ("https://example.com/v1", "auto", "k"))
        with self.assertRaises(ConfigError):
            parse_provider_spec("bad")

    def test_classify_and_cost(self):
        self.assertEqual(classify_error(401), "auth")
        self.assertEqual(classify_error(429), "rate_limit")
        self.assertEqual(classify_error(503), "server")
        p = Provider("a", "https://x/v1", "m", price_in=1.0, price_out=2.0)
        self.assertAlmostEqual(compute_cost(p, 1_000_000, 500_000), 2.0)
        self.assertIsNone(compute_cost(Provider("a", "u", "m"), 10, 10))

    def test_race_stream(self):
        p = Provider("groq", "https://x/v1", "m", "secret", 0, 0)
        with mock.patch("llm_race.core.urllib.request.urlopen",
                        return_value=sse_response(["Hel", "lo"], {"prompt_tokens": 5, "completion_tokens": 2})):
            r = race_one(p, "hi")
        self.assertTrue(r.ok)
        self.assertEqual(r.output, "Hello")
        self.assertEqual((r.prompt_tokens, r.completion_tokens), (5, 2))
        self.assertEqual(r.cost_usd, 0)
        self.assertIsNotNone(r.ttft_ms)
        self.assertNotIn("secret", json.dumps(r.to_dict(True)))

    def test_race_http_error(self):
        p = Provider("groq", "https://x/v1", "m", "k")
        err = urllib.error.HTTPError("u", 429, "slow", {}, io.BytesIO(b""))
        with mock.patch("llm_race.core.urllib.request.urlopen", side_effect=err):
            r = race_one(p, "hi")
        self.assertFalse(r.ok)
        self.assertEqual(r.error_class, "rate_limit")

    def test_config_rejects_inline_key(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.json"
            f.write_text(json.dumps({"providers": [
                {"name": "a", "base_url": "https://x/v1", "model": "m", "api_key": "nope"}]}))
            with self.assertRaises(ConfigError):
                load_config(f, {})

    def test_render_and_cli_no_provider(self):
        p = Provider("groq", "https://x/v1", "m", "k", 0, 0)
        with mock.patch("llm_race.core.urllib.request.urlopen",
                        return_value=sse_response(["ok"])):
            r = race_one(p, "hi")
        self.assertIn("groq", render_table([r]))
        self.assertIn("| groq |", render_markdown([r]))
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(main(["hello"]), 2)


if __name__ == "__main__":
    unittest.main()
