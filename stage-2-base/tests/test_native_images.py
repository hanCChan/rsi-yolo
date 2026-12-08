"""Synthetic protocol tests; no live call or scientific interpretation."""

import base64
from dataclasses import replace
import json

import pytest

from agent.session import _bounded_message
from astra_api.config import load_settings
from astra_api.ducc_backend import DuccBackend, native_image_prompt
from astra_api.errors import APIError


def messages(data=None, tool_name="view_case_image"):
    data = data or base64.b64encode(b"\xff\xd8\xff\xe0synthetic").decode()
    return [
        {"role": "user", "content": "inspect authorized image"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "view1", "type": "function", "function": {
                "name": tool_name, "arguments": '{"case_id":"one:tp:0"}'}}]},
        {"role": "tool", "tool_call_id": "view1", "content": json.dumps({
            "ok": True, "observation": {"native_images": [{
                "media_type": "image/jpeg", "data": data, "caption": "real image fixture"}]},
        })},
    ]


def test_base64_is_native_not_text_and_transcript_is_untouched():
    transcript = messages()
    original = json.dumps(transcript)
    clean, images = native_image_prompt(transcript)
    assert len(images) == 1
    assert images[0]["source"]["type"] == "base64"
    assert images[0]["source"]["data"] not in clean[-1]["content"]
    assert json.dumps(transcript) == original


def test_unknown_tool_cannot_attach_native_images():
    clean, images = native_image_prompt(messages(tool_name="untrusted_tool"))
    assert not images


def test_invalid_host_image_fails_closed():
    with pytest.raises(APIError) as caught:
        native_image_prompt(messages(data="not-a-jpeg"))
    assert caught.value.code == "invalid_image"


def test_context_does_not_split_image_bytes():
    data = base64.b64encode(b"\xff\xd8" + b"x" * 18000).decode()
    message = messages(data=data)[-1]
    # TrafficSession uses the existing explicit per-tool message limit. The
    # generic session's default 12K text limit stays unchanged for old runs.
    bounded = _bounded_message(message, tool_limit=262144, assistant_limit=12000)
    assert bounded["content"] == message["content"]
    assert json.loads(bounded["content"])["observation"]["native_images"][0]["data"] == data


def test_cli_stream_input_and_unique_final_envelope(tmp_path):
    settings = replace(load_settings(environ={"RSI_DUCC_USERNAME": "test-account"}),
                       state_dir=tmp_path)
    captured = []

    def executor(command, prompt, **kwargs):
        captured.append((command, json.loads(prompt)))
        return (json.dumps({"type": "system", "subtype": "init"}) + "\n"
                + json.dumps({"type": "result", "is_error": False,
                              "result": "synthetic output",
                              "modelUsage": {"gpt-6.2-astra": {"inputTokens": 10,
                                                            "outputTokens": 2}}})
                + "\n").encode()

    result = DuccBackend(settings, executor=executor).invoke({"messages": messages()})
    command, stream = captured[0]
    assert command[command.index("--input-format") + 1] == "stream-json"
    assert command[command.index("--output-format") + 1] == "stream-json"
    assert "--verbose" in command
    assert stream["type"] == "user"
    content = stream["message"]["content"]
    assert [block["type"] for block in content] == ["text", "text", "image"]
    assert content[-1]["source"]["data"] not in content[0]["text"]
    assert result["metadata"]["native_image_count"] == 1
    assert result["result"] == "synthetic output"
