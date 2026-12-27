"""Mock-device dispatch: every schema tool changes only its own state field."""

import pytest

from tools_api.executor import SCHEMAS, MockDevice, validate_target


def _call(tool, **arguments):
    return {"tool": tool, "arguments": arguments}


EFFECTS = [
    (_call("set_lighting", zone="desk", color="red", effect="wave"),
     "lighting", {"desk": ("red", "wave")}),
    (_call("set_dpi", dpi=3200), "dpi", 3200),
    (_call("set_macro", key="F2", action="screenshot"), "macros", {"F2": "screenshot"}),
    (_call("set_fan_profile", profile="quiet"), "fan", "quiet"),
    (_call("set_performance_profile", profile="turbo"), "performance", "turbo"),
    (_call("launch_app", name="notes"), "apps", ["notes"]),
    (_call("set_volume", percent=0), "volume", 0),
    (_call("toggle_mic", enabled=False), "mic_enabled", False),
    (_call("set_brightness", percent=100), "brightness", 100),
    (_call("set_sleep_timer", minutes=15), "sleep_minutes", 15),
]


@pytest.mark.parametrize(("call", "field", "value"), EFFECTS,
                         ids=[call["tool"] for call, _, _ in EFFECTS])
def test_each_setting_tool_changes_only_its_field(call, field, value):
    before = MockDevice().state
    after = MockDevice().execute({"calls": [call]})
    assert after[field] == value
    assert {key: item for key, item in after.items() if key != field} == \
        {key: item for key, item in before.items() if key != field}


def test_every_schema_tool_is_covered_by_a_dispatch_or_read_only_case():
    read_only = {name for name, properties in SCHEMAS.items() if not properties}
    assert {call["tool"] for call, _, _ in EFFECTS} | read_only | {"close_app"} == set(SCHEMAS)
    device = MockDevice()
    before = device.state.copy()
    assert device.execute({"calls": [_call(name) for name in sorted(read_only)]}) == before


def test_launch_is_idempotent_and_close_removes_only_that_app():
    device = MockDevice()
    device.execute({"calls": [_call("launch_app", name="notes"),
                              _call("launch_app", name="browser"),
                              _call("launch_app", name="notes")]})
    assert device.state["apps"] == ["browser", "notes"]
    device.execute({"calls": [_call("close_app", name="notes"),
                              _call("close_app", name="calculator")]})
    assert device.state["apps"] == ["browser"]


def test_one_invalid_call_in_a_batch_changes_nothing():
    device = MockDevice()
    before = device.state.copy()
    with pytest.raises(ValueError, match="invalid tool output"):
        device.execute({"calls": [_call("set_dpi", dpi=400), _call("set_volume", percent=101)]})
    assert device.state == before


@pytest.mark.parametrize("target", [
    {"refusal": "That is outside what this device can do."},
    {"clarification": "Which zone should change colour?"},
])
def test_refusal_or_clarification_leaves_state_unchanged(target):
    device = MockDevice()
    assert device.execute(target) == MockDevice().state


@pytest.mark.parametrize("target", [
    {"refusal": "   "}, {"clarification": ""}, {"refusal": "no", "calls": []}, {"calls": []},
    {"calls": [{"tool": "set_dpi"}]}, {"calls": ["set_dpi"]}, ["calls"],
    {"calls": [{"tool": ["set_dpi"], "arguments": {"dpi": 800}}]},
])
def test_malformed_targets_are_rejected(target):
    assert not validate_target(target)
