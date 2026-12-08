"""Every tool and resource through a real MCP client session, and the loopback rule for --http."""

from __future__ import annotations

import json

import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextResourceContents
from pydantic import AnyUrl

from roarm_mcp.arm import Arm
from roarm_mcp.cli import _is_loopback  # pyright: ignore[reportPrivateUsage]
from roarm_mcp.server import create_server
from roarm_mcp.sim import SimTransport


async def test_every_tool_and_resource_round_trips() -> None:
    server = create_server(Arm(SimTransport(realtime=False)))
    async with create_connected_server_and_client_session(server._mcp_server) as client:  # pyright: ignore[reportPrivateUsage]
        limits = await client.call_tool("get_limits", {})
        assert limits.isError is False and limits.structuredContent is not None
        envelope = limits.structuredContent["limits"]
        assert envelope["fixed_at_startup"] is True

        state = await client.call_tool("get_state", {})
        assert state.isError is False and state.structuredContent is not None
        joints = state.structuredContent["state"]["joints_deg"]
        assert len(joints) == 5 and state.structuredContent["state"]["moving"] is False

        target = list(joints.values())
        target[0] += 10.0  # turn the base a little: inside every limit from the rest pose
        moved = await client.call_tool("move_joints", {"joints_deg": target, "speed": 1.0})
        assert moved.isError is False, moved.structuredContent
        assert moved.structuredContent is not None
        base_after = moved.structuredContent["state"]["joints_deg"]["base"]
        assert base_after == pytest.approx(target[0], abs=1.0)

        grip = await client.call_tool("gripper", {"opening": 0.2, "speed": 1.0})
        assert grip.isError is False and grip.structuredContent is not None
        assert grip.structuredContent["state"]["gripper_opening"] == pytest.approx(0.2, abs=0.05)

        rest = await client.call_tool("rest", {"speed": 1.0})
        assert rest.isError is False and rest.structuredContent is not None
        assert rest.structuredContent["state"]["joints_deg"]["base"] == pytest.approx(0.0, abs=1.0)

        # The limits resource is the same envelope get_limits returns.
        res = await client.read_resource(AnyUrl("roarm://limits"))
        content = res.contents[0]
        assert isinstance(content, TextResourceContents)
        assert json.loads(content.text) == envelope

        # The trace resource lists each acting call with its verdict, oldest first.
        res = await client.read_resource(AnyUrl("roarm://trace/latest"))
        content = res.contents[0]
        assert isinstance(content, TextResourceContents)
        trace = json.loads(content.text)
        acting = [(e["tool"], e["result"]["ok"]) for e in trace]
        assert acting[-3:] == [("move_joints", True), ("gripper", True), ("rest", True)]


async def test_a_refused_move_is_traced_and_leaves_the_arm_still() -> None:
    server = create_server(Arm(SimTransport(realtime=False)))
    async with create_connected_server_and_client_session(server._mcp_server) as client:  # pyright: ignore[reportPrivateUsage]
        before = await client.call_tool("get_state", {})
        bad = await client.call_tool("move_joints", {"joints_deg": [0, 0, 0, 0, 359]})
        assert bad.isError is True and bad.structuredContent is not None
        assert bad.structuredContent["refusal"]["code"] == "JOINT_LIMIT"
        after = await client.call_tool("get_state", {})
        assert before.structuredContent is not None and after.structuredContent is not None
        assert after.structuredContent["state"]["joints_deg"] == before.structuredContent["state"]["joints_deg"]

        res = await client.read_resource(AnyUrl("roarm://trace/latest"))
        content = res.contents[0]
        assert isinstance(content, TextResourceContents)
        last = json.loads(content.text)[-1]
        assert last["tool"] == "move_joints" and last["result"]["refusal"]["code"] == "JOINT_LIMIT"


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("::1", True),
        ("localhost", True),
        ("0.0.0.0", False),
        ("192.168.1.10", False),
        ("::", False),
        ("example.com", False),  # a name other than localhost is never trusted to resolve to loopback
        ("", False),
    ],
)
def test_loopback_rule(host: str, loopback: bool) -> None:
    assert _is_loopback(host) is loopback
