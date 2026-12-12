from __future__ import annotations

import json
import time
from typing import Any, Callable
import unittest
from unittest.mock import patch

from benchmarks.qwen3_comparison.adapters import (
    AdapterError, GenerationObservation, _event_payloads, generate,
)


# Historical request/response contracts are fixtures only. No HTTP transport.
def _fixture_stream(*args):
    raise AssertionError("an archived response fixture is required")


def replay(
    engine: dict[str, Any],
    input_token_ids: list[int],
    output_tokens: int,
    timeout_seconds: float,
    encode: Callable[[str], list[int]],
) -> GenerationObservation:
    adapter = engine["adapter"]
    if adapter == "vllm-completions-sse-v1":
        return _generate_vllm(engine, input_token_ids, output_tokens, timeout_seconds, encode)
    if adapter == "sglang-generate-sse-v1":
        return _generate_sglang(engine, input_token_ids, output_tokens, timeout_seconds, encode)
    raise AdapterError("unknown archived adapter")


def _generate_vllm(
    engine: dict[str, Any],
    input_ids: list[int],
    output_limit: int,
    timeout: float,
    _encode: Callable[[str], list[int]],
) -> GenerationObservation:
    body = {
        "model": engine["model_alias"],
        "prompt": input_ids,
        "max_tokens": output_limit,
        "temperature": 0,
        "top_p": 1,
        "n": 1,
        "seed": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    output = ""
    token_ids: list[int] = []
    timestamps: list[int] = []
    chunks = 0
    reported: int | None = None
    with _fixture_stream(engine["endpoint"], body, timeout) as response:
        status = response.status
        if status < 200 or status >= 300:
            raise AdapterError(f"vLLM returned HTTP {status}")
        for event in _event_payloads(response):
            usage = event.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                reported = usage["completion_tokens"]
            choices = event.get("choices", [])
            if not choices:
                continue
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                raise AdapterError("vLLM stream choices are ambiguous")
            fragment = choices[0].get("text", "")
            if not isinstance(fragment, str):
                raise AdapterError("vLLM stream text is invalid")
            raw_token_ids = choices[0].get("token_ids")
            if raw_token_ids is None and not fragment:
                raw_token_ids = []
            if not isinstance(raw_token_ids, list) or any(
                not isinstance(token_id, int)
                or isinstance(token_id, bool)
                or token_id < 0
                for token_id in raw_token_ids
            ):
                raise AdapterError("vLLM stream omitted exact output token IDs")
            if raw_token_ids:
                chunks += 1
                timestamps.extend([time.perf_counter_ns()] * len(raw_token_ids))
                token_ids.extend(raw_token_ids)
            output += fragment
        terminal = time.perf_counter_ns()
    return GenerationObservation(output, token_ids, timestamps, terminal, status, reported, chunks)


def _generate_sglang(
    engine: dict[str, Any],
    input_ids: list[int],
    output_limit: int,
    timeout: float,
    _encode: Callable[[str], list[int]],
) -> GenerationObservation:
    body = {
        "input_ids": input_ids,
        "sampling_params": {
            "max_new_tokens": output_limit,
            "stop": None,
            "stop_token_ids": [],
            "temperature": 0,
            "top_p": 1,
            "top_k": 1,
            "min_p": 0,
            "frequency_penalty": 0,
            "presence_penalty": 0,
            "repetition_penalty": 1,
            "min_new_tokens": 0,
            "n": 1,
            "json_schema": None,
            "regex": None,
            "ebnf": None,
            "structural_tag": None,
            "ignore_eos": True,
            "logit_bias": None,
            "custom_params": None,
            "stream_interval": 1,
        },
        "stream": True,
    }
    output = ""
    token_ids: list[int] = []
    timestamps: list[int] = []
    chunks = 0
    reported: int | None = None
    with _fixture_stream(engine["endpoint"], body, timeout) as response:
        status = response.status
        if status < 200 or status >= 300:
            raise AdapterError(f"SGLang returned HTTP {status}")
        for event in _event_payloads(response):
            raw_token_ids = event.get("output_ids")
            if not isinstance(raw_token_ids, list) or any(
                not isinstance(token_id, int)
                or isinstance(token_id, bool)
                or token_id < 0
                for token_id in raw_token_ids
            ):
                raise AdapterError("SGLang stream omitted exact output token IDs")
            if raw_token_ids[: len(token_ids)] != token_ids:
                raise AdapterError("SGLang output-token stream is not cumulative")
            new_token_ids = raw_token_ids[len(token_ids) :]
            token_ids = list(raw_token_ids)
            if new_token_ids:
                chunks += 1
                timestamps.extend([time.perf_counter_ns()] * len(new_token_ids))
            meta = event.get("meta_info")
            if isinstance(meta, dict) and isinstance(meta.get("completion_tokens"), int):
                reported = meta["completion_tokens"]
        terminal = time.perf_counter_ns()
    return GenerationObservation(output, token_ids, timestamps, terminal, status, reported, chunks)


class FixtureResponse:
    def __init__(self, events):
        self.status = 200
        self.lines = []
        for event in events:
            if isinstance(event, bytes):
                self.lines.append(event)
            else:
                self.lines.append(
                    b"data: "
                    + json.dumps(event, separators=(",", ":")).encode()
                    + b"\n\n"
                )
        self.lines.append(b"data: [DONE]\n\n")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def __iter__(self):
        return iter(self.lines)


class AdapterTests(unittest.TestCase):
    def test_retired_engines_cannot_send_requests(self):
        with patch("benchmarks.qwen3_comparison.adapters._post_stream") as stream:
            for name in ("vllm-completions-sse-v1", "sglang-generate-sse-v1"):
                with self.assertRaisesRegex(AdapterError, "unknown engine adapter"):
                    generate(self.engine(name), [1], 1, 5, lambda text: [])
            stream.assert_not_called()

    def engine(self, adapter):
        return {
            "adapter": adapter,
            "endpoint": "http://127.0.0.1:8199/generate",
            "model_alias": "Qwen3-0.6B",
        }

    def test_vllm_uses_exact_token_id_prompt(self):
        captured = []

        def post(url, body, timeout):
            captured.append((url, body, timeout))
            return FixtureResponse(
                [
                    {"choices": [{"text": "a", "token_ids": [97]}]},
                    {"choices": [], "usage": {"completion_tokens": 1}},
                ]
            )

        with patch(__name__ + "._fixture_stream", post):
            observation = replay(
                self.engine("vllm-completions-sse-v1"),
                [11, 12],
                4,
                5,
                lambda text: [ord(character) for character in text],
            )
        self.assertEqual(observation.output_token_ids, [97])
        body = captured[0][1]
        self.assertEqual(body["prompt"], [11, 12])
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 4)
        self.assertIs(body["return_token_ids"], True)
        self.assertNotIn("stream_interval", body)
        self.assertIs(body["ignore_eos"], True)

    def test_sglang_cumulative_stream_is_not_duplicated(self):
        captured = []

        def post(url, body, timeout):
            captured.append((url, body, timeout))
            return FixtureResponse(
                [
                    {
                        "output_ids": [97],
                        "meta_info": {"completion_tokens": 1},
                    },
                    {
                        "output_ids": [97, 98],
                        "meta_info": {"completion_tokens": 2},
                    },
                ]
            )

        with patch(__name__ + "._fixture_stream", post):
            observation = replay(
                self.engine("sglang-generate-sse-v1"),
                [21],
                8,
                5,
                lambda text: [ord(character) for character in text],
            )
        self.assertEqual(observation.output_text, "")
        self.assertEqual(observation.output_token_ids, [97, 98])
        body = captured[0][1]
        self.assertEqual(body["input_ids"], [21])
        self.assertEqual(
            body["sampling_params"],
            {
                "max_new_tokens": 8,
                "stop": None,
                "stop_token_ids": [],
                "temperature": 0,
                "top_p": 1,
                "top_k": 1,
                "min_p": 0,
                "frequency_penalty": 0,
                "presence_penalty": 0,
                "repetition_penalty": 1,
                "min_new_tokens": 0,
                "n": 1,
                "json_schema": None,
                "regex": None,
                "ebnf": None,
                "structural_tag": None,
                "ignore_eos": True,
                "logit_bias": None,
                "custom_params": None,
                "stream_interval": 1,
            },
        )

    def test_llama_cpp_uses_exact_tokens_and_disables_prompt_cache(self):
        captured = []

        def post(url, body, timeout):
            captured.append((url, body, timeout))
            return FixtureResponse(
                [
                    {"content": "a", "tokens": [97], "stop": False},
                    {"content": "b", "tokens": [98], "stop": False},
                    {"content": "", "tokens": [], "stop": True},
                ]
            )

        with patch("benchmarks.qwen3_comparison.adapters._post_stream", post):
            observation = generate(
                self.engine("llama-cpp-completion-sse-v1"),
                [21, 22],
                2,
                5,
                lambda text: [],
            )
        self.assertEqual(observation.output_text, "ab")
        self.assertEqual(observation.output_token_ids, [97, 98])
        self.assertEqual(observation.stream_chunk_count, 2)
        body = captured[0][1]
        self.assertEqual(body["prompt"], [21, 22])
        self.assertEqual(body["n_predict"], 2)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["top_k"], 1)
        self.assertIs(body["cache_prompt"], False)
        self.assertIs(body["return_tokens"], True)
        self.assertIs(body["ignore_eos"], True)

    def test_llama_cpp_requires_terminal_stop(self):
        response = FixtureResponse(
            [{"content": "a", "tokens": [97], "stop": False}]
        )
        with patch(
            "benchmarks.qwen3_comparison.adapters._post_stream",
            lambda url, body, timeout: response,
        ):
            with self.assertRaisesRegex(AdapterError, "terminal event"):
                generate(
                    self.engine("llama-cpp-completion-sse-v1"),
                    [1],
                    1,
                    5,
                    lambda text: [],
                )

    def test_baselines_fail_closed_without_exact_output_token_ids(self):
        for adapter, event in (
            ("vllm-completions-sse-v1", {"choices": [{"text": "a"}]}),
            (
                "sglang-generate-sse-v1",
                {"meta_info": {"completion_tokens": 1}},
            ),
        ):
            with self.subTest(adapter=adapter), patch(
                __name__ + "._fixture_stream",
                lambda url, body, timeout, event=event: FixtureResponse([event]),
            ):
                with self.assertRaises(AdapterError):
                    replay(self.engine(adapter), [1], 1, 5, lambda text: [97])

    def test_sglang_rejects_non_cumulative_output_ids(self):
        response = FixtureResponse(
            [
                {"output_ids": [97], "meta_info": {}},
                {"output_ids": [98], "meta_info": {}},
            ]
        )
        with patch(
            __name__ + "._fixture_stream",
            lambda url, body, timeout: response,
        ):
            with self.assertRaisesRegex(AdapterError, "not cumulative"):
                replay(
                    self.engine("sglang-generate-sse-v1"),
                    [1],
                    2,
                    5,
                    lambda text: [97, 98],
                )

    def test_sglang_cumulative_stream_preserves_repeated_token_ids(self):
        response = FixtureResponse(
            [
                {"output_ids": [97], "meta_info": {}},
                {"output_ids": [97, 97], "meta_info": {}},
            ]
        )
        with patch(
            __name__ + "._fixture_stream",
            lambda url, body, timeout: response,
        ):
            observation = replay(
                self.engine("sglang-generate-sse-v1"),
                [1],
                2,
                5,
                lambda text: [97, 97],
            )
        self.assertEqual(observation.output_token_ids, [97, 97])

    def test_stream_engine_error_fails_even_when_done_follows(self):
        response = FixtureResponse([{"error": {"message": "bad request"}}])
        with patch(
            __name__ + "._fixture_stream",
            lambda url, body, timeout: response,
        ):
            with self.assertRaisesRegex(AdapterError, "engine error"):
                replay(
                    self.engine("sglang-generate-sse-v1"),
                    [1],
                    1,
                    5,
                    lambda text: [97],
                )

    def test_stream_without_done_fails_closed(self):
        response = FixtureResponse([{"choices": [{"text": "a", "token_ids": [97]}]}])
        response.lines.pop()
        with patch(
            __name__ + "._fixture_stream",
            lambda url, body, timeout: response,
        ):
            with self.assertRaisesRegex(AdapterError, "without the terminal"):
                replay(
                    self.engine("vllm-completions-sse-v1"),
                    [1],
                    1,
                    5,
                    lambda text: [97],
                )

    def test_lunaflux_bridge_retains_exact_output_token_id(self):
        captured = []

        def post(url, body, timeout):
            captured.append((url, body, timeout))
            return FixtureResponse(
                [
                    {
                        "schema": "lunaflux.benchmark-token.v1",
                        "token_id": 7,
                        "text": "a",
                    },
                    {
                        "schema": "lunaflux.benchmark-terminal.v1",
                        "text": "b",
                    },
                ]
            )

        with patch("benchmarks.qwen3_comparison.adapters._post_stream", post):
            observation = generate(
                self.engine("lunaflux-token-ids-sse-v1"),
                [31],
                2,
                5,
                lambda text: [],
            )
        self.assertEqual(observation.output_token_ids, [7])
        self.assertEqual(observation.output_text, "ab")
        body = captured[0][1]
        self.assertEqual(body["input_token_ids"], [31])
        self.assertEqual(body["sampling"]["mode"], "greedy")
        self.assertIs(body["sampling"]["ignore_eos"], True)

    def test_lunaflux_bridge_requires_one_typed_terminal_event(self):
        for events in (
            [
                {
                    "schema": "lunaflux.benchmark-token.v1",
                    "token_id": 7,
                    "text": "a",
                }
            ],
            [{"schema": "lunaflux.benchmark-terminal.v1"}],
            [
                {"schema": "lunaflux.benchmark-terminal.v1", "text": ""},
                {"schema": "lunaflux.benchmark-terminal.v1", "text": ""},
            ],
        ):
            with self.subTest(events=events), patch(
                "benchmarks.qwen3_comparison.adapters._post_stream",
                lambda url, body, timeout, events=events: FixtureResponse(events),
            ):
                with self.assertRaises(AdapterError):
                    generate(
                        self.engine("lunaflux-token-ids-sse-v1"),
                        [31],
                        2,
                        5,
                        lambda text: [],
                    )

    def test_non_sse_payload_fails_closed(self):
        with patch(
            __name__ + "._fixture_stream",
            lambda url, body, timeout: FixtureResponse([b"not-sse\n"]),
        ):
            with self.assertRaises(AdapterError):
                replay(
                    self.engine("vllm-completions-sse-v1"),
                    [1],
                    1,
                    5,
                    lambda text: [],
                )


if __name__ == "__main__":
    unittest.main()
