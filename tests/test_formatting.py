"""Protect the shared SFT/DPO/eval chat-template contract in train.formatting."""

import json

from tools_api.executor import SCHEMAS
from train.formatting import messages, render


def test_device_row_gets_the_mock_device_system_prompt_and_full_catalog():
    row = {"source": "synthetic_device", "prompt": "set mouse dpi to 800",
           "target": {"calls": [{"tool": "set_dpi", "arguments": {"dpi": 800}}]}}
    turns = messages(row, include_answer=True)
    assert turns[0]["role"] == "system"
    assert "You control only this mock local device" in turns[0]["content"]
    catalog = json.loads(turns[0]["content"].split("Available tools: ", 1)[1])
    assert {tool["name"] for tool in catalog} == set(SCHEMAS)
    assert turns[1] == {"role": "user", "content": row["prompt"]}
    assert turns[2]["content"] == json.dumps(row["target"], separators=(",", ":"),
                                              sort_keys=True)


def test_general_function_row_does_not_claim_to_control_the_mock_device():
    # Public Glaive rows carry an arbitrary real-world API tool (data.build_mix.convert_glaive),
    # not a mock-device one, and data.clean only accepts a "calls" target for this source.
    row = {"source": "general_function", "prompt": "what is the weather in Boston",
           "tools": [{"name": "get_weather", "parameters": {
               "type": "object", "properties": {"city": {"type": "string"}},
               "required": ["city"], "additionalProperties": False}}],
           "target": {"calls": [{"tool": "get_weather", "arguments": {"city": "Boston"}}]}}
    turns = messages(row, include_answer=True)
    system = turns[0]["content"]
    assert "mock local device" not in system
    assert "clarification" not in system and "refusal" not in system
    catalog = json.loads(system.split("Available tools: ", 1)[1])
    assert catalog == [{"name": "get_weather", "parameters": row["tools"][0]["parameters"]}]
    assert "set_dpi" not in system  # the device catalog must not leak into public rows
    assert turns[2]["content"] == json.dumps(row["target"], separators=(",", ":"),
                                              sort_keys=True)


def test_general_chat_row_uses_a_plain_assistant_prompt():
    row = {"source": "general_chat", "prompt": "explain photosynthesis",
           "target": {"text": "Plants convert light into chemical energy."}}
    turns = messages(row, include_answer=True)
    assert turns[0] == {"role": "system", "content": "Answer the user helpfully and concisely."}
    assert turns[2] == {"role": "assistant", "content": row["target"]["text"]}


def test_include_answer_false_omits_the_assistant_turn():
    row = {"source": "synthetic_device", "prompt": "show battery level",
           "target": {"calls": [{"tool": "get_battery", "arguments": {}}]}}
    assert len(messages(row, include_answer=False)) == 2


class _FakeTokenizer:
    def apply_chat_template(self, turns, tokenize=False, add_generation_prompt=False):
        return json.dumps({"turns": turns, "add_generation_prompt": add_generation_prompt})


def test_render_passes_generation_prompt_flag_only_when_answer_is_omitted():
    row = {"source": "synthetic_device", "prompt": "show battery level",
           "target": {"calls": [{"tool": "get_battery", "arguments": {}}]}}
    tokenizer = _FakeTokenizer()
    with_answer = json.loads(render(row, tokenizer, include_answer=True))
    without_answer = json.loads(render(row, tokenizer, include_answer=False))
    assert with_answer["add_generation_prompt"] is False
    assert without_answer["add_generation_prompt"] is True
    assert len(with_answer["turns"]) == 3
    assert len(without_answer["turns"]) == 2
