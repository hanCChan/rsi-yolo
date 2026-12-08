"""Offline contract tests. No model, credential, or external network is used."""

import unittest

from astra_api.contracts import canonical, parse_json, validate_messages, validate_tools
from astra_api.errors import APIError


class ContractTests(unittest.TestCase):
    def test_json_rejects_duplicates_and_nonfinite(self):
        for value in (b'{"a":1,"a":2}', b'{"a":NaN}', b'\xff', b'['):
            with self.subTest(value=value), self.assertRaises(APIError):
                parse_json(value)

    def test_canonical_is_stable(self):
        self.assertEqual(canonical({"b": 1, "a": 2}), canonical({"a": 2, "b": 1}))
        with self.assertRaises(APIError):
            canonical({"a": float("inf")})

    def test_messages_and_text_blocks(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]
        self.assertEqual(validate_messages(messages), messages)
        with self.assertRaises(APIError):
            validate_messages([{"role": "user", "content": [{"type": "image_url", "url": "x"}]}])

    def test_tool_exchange(self):
        call = {"id": "c1", "type": "function",
                "function": {"name": "inspect", "arguments": "{}"}}
        messages = [{"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "content": "done", "tool_call_id": "c1"}]
        self.assertEqual(validate_messages(messages), messages)

    def test_unknown_and_missing_message_fields(self):
        for messages in (
            [], [{"role": "user", "content": "x", "endpoint": "arbitrary"}],
            [{"role": "tool", "content": "x"}], [{"role": "other", "content": "x"}],
            [{"role": "assistant", "content": None}],
        ):
            with self.subTest(messages=messages), self.assertRaises(APIError):
                validate_messages(messages)

    def test_size_limits(self):
        with self.assertRaises(APIError):
            validate_messages([{"role": "user", "content": "too large"}], max_bytes=8)

    def test_tools_are_declarations_not_code(self):
        tool = {"type": "function", "function": {"name": "inspect",
                "parameters": {"type": "object", "properties": {}}}}
        self.assertEqual(validate_tools([tool]), [tool])
        for tools in ([tool, tool], [{"type": "code", "function": {}}]):
            with self.assertRaises(APIError):
                validate_tools(tools)


if __name__ == "__main__":
    unittest.main()
