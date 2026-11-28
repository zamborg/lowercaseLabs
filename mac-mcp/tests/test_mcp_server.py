"""MCP server tests: tool list, exact pre-move snapshot, hints, and calls over fixtures."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from mcp import Client
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from conftest import JARED_ID, MacFixture
from mac_mcp.chatdb import ChatStore
from mac_mcp.main import build_mac_mcp_server
from mac_mcp.messages import MessagesIndex
from mac_mcp.send import MessageSender
from mac_mcp.shell import TmuxShellRunner

READ_ONLY_TOOLS = {
    "contacts_search",
    "contacts_get",
    "messages_threads",
    "messages_read",
    "messages_search",
}
ALL_TOOLS = READ_ONLY_TOOLS | {"messages_send", "shell_run"}

# Exact pre-move tools/list snapshot captured from v0.3.1 before carving out into mac-mcp.
# out into mac-mcp (names, inputSchema, annotations — ignoring description wording).
PRE_MOVE_TOOLS_SNAPSHOT = [
    {
        "annotations": {
            "destructiveHint": False,
            "openWorldHint": False,
            "readOnlyHint": True,
        },
        "inputSchema": {
            "properties": {
                "limit": {"default": 10, "maximum": 50, "minimum": 1, "type": "integer"},
                "query": {
                    "description": "Name, nickname, company, phone, or email.",
                    "type": "string",
                },
            },
            "required": ["query"],
            "type": "object",
        },
        "name": "contacts_search",
    },
    {
        "annotations": {
            "destructiveHint": False,
            "openWorldHint": False,
            "readOnlyHint": True,
        },
        "inputSchema": {
            "properties": {
                "id": {"description": "Contact id from contacts_search.", "type": "string"},
            },
            "required": ["id"],
            "type": "object",
        },
        "name": "contacts_get",
    },
    {
        "annotations": {
            "destructiveHint": False,
            "openWorldHint": False,
            "readOnlyHint": True,
        },
        "inputSchema": {
            "properties": {
                "limit": {"default": 20, "maximum": 100, "minimum": 1, "type": "integer"},
                "query": {
                    "description": "Optional filter on group name, participant name, phone, or email.",
                    "type": "string",
                },
                "since": {
                    "description": "Optional ISO 8601 time; only threads active since then.",
                    "type": "string",
                },
            },
            "type": "object",
        },
        "name": "messages_threads",
    },
    {
        "annotations": {
            "destructiveHint": False,
            "openWorldHint": False,
            "readOnlyHint": True,
        },
        "inputSchema": {
            "properties": {
                "before": {
                    "description": "Cursor `next_before` from a previous call, or an ISO 8601 time.",
                    "type": "string",
                },
                "chat": {"description": "chat_id, phone, email, or contact id.", "type": "string"},
                "limit": {"default": 50, "maximum": 200, "minimum": 1, "type": "integer"},
            },
            "required": ["chat"],
            "type": "object",
        },
        "name": "messages_read",
    },
    {
        "annotations": {
            "destructiveHint": False,
            "openWorldHint": False,
            "readOnlyHint": True,
        },
        "inputSchema": {
            "properties": {
                "handle": {
                    "description": "Optional phone, email, chat identifier, or contact name filter.",
                    "type": "string",
                },
                "limit": {"default": 20, "maximum": 50, "minimum": 1, "type": "integer"},
                "query": {"description": "Search terms.", "type": "string"},
                "since": {
                    "description": "Optional ISO 8601 minimum date (UTC).",
                    "type": "string",
                },
            },
            "required": ["query"],
            "type": "object",
        },
        "name": "messages_search",
    },
    {
        "annotations": {
            "destructiveHint": False,
            "openWorldHint": True,
        },
        "inputSchema": {
            "properties": {
                "text": {"description": "Message text.", "maxLength": 4000, "type": "string"},
                "to": {"description": "Phone, email, chat_id, or contact id.", "type": "string"},
            },
            "required": ["to", "text"],
            "type": "object",
        },
        "name": "messages_send",
    },
    {
        "annotations": {
            "destructiveHint": False,
            "openWorldHint": True,
            "readOnlyHint": False,
        },
        "inputSchema": {
            "properties": {
                "command": {"description": "Shell command or script to execute.", "type": "string"},
                "reset": {
                    "default": False,
                    "description": "If pane is busy, send Ctrl-C before running.",
                    "type": "boolean",
                },
                "timeout_s": {
                    "default": 30,
                    "maximum": 300,
                    "minimum": 1,
                    "type": "number",
                },
            },
            "required": ["command"],
            "type": "object",
        },
        "name": "shell_run",
    },
]


async def test_mac_mcp_stdio_tools_annotations_and_pre_move_snapshot(tmp_path: Path) -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "mac_mcp",
            "--chat-db",
            str(tmp_path / "chat.db"),
            "--index-db",
            str(tmp_path / "messages.db"),
            "--addressbook-root",
            str(tmp_path / "AddressBook"),
            "--tmux-socket",
            "mac-mcp-unit",
        ],
    )
    async with (
        stdio_client(params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        listed = await client.list_tools()
        by_name = {t.name: t for t in listed.tools}
        assert set(by_name) == ALL_TOOLS

        # Snapshot assertion: names, schemas, and annotations match pre-move output verbatim.
        actual_snapshot = [
            {
                "name": t.name,
                "inputSchema": t.input_schema,
                "annotations": (
                    t.annotations.model_dump(by_alias=True, exclude_none=True)
                    if t.annotations
                    else None
                ),
            }
            for t in listed.tools
        ]
        assert actual_snapshot == PRE_MOVE_TOOLS_SNAPSHOT

        # Descriptions contain no ZOS branding
        for t in listed.tools:
            assert "zos" not in (t.description or "").lower(), t.name

        for name in READ_ONLY_TOOLS:
            ann = by_name[name].annotations
            assert ann is not None
            assert ann.read_only_hint is True, name
            assert ann.destructive_hint is False
            assert ann.open_world_hint is False

        send = by_name["messages_send"].annotations
        assert send is not None
        assert send.read_only_hint is None
        assert "contacts_search" in (by_name["messages_send"].description or "")
        assert "Shortcuts" in (by_name["messages_send"].description or "")

        sr = by_name["shell_run"]
        assert sr.annotations is not None
        assert sr.annotations.read_only_hint is False
        assert sr.annotations.open_world_hint is True


def _payload(result) -> dict:
    return json.loads(result.content[0].text)


async def test_in_process_text_jared_workflow(mac_fixture: MacFixture) -> None:
    calls: list[list[str]] = []

    async def runner(argv: Sequence[str]) -> tuple[int, str, str]:
        calls.append(list(argv))
        return 0, "", ""

    store = ChatStore(mac_fixture.chat_db, mac_fixture.contacts)
    server = build_mac_mcp_server(
        MessagesIndex(mac_fixture.chat_db, mac_fixture.index_db, contacts=mac_fixture.contacts),
        TmuxShellRunner(socket_name="mac-mcp-unit-never-used"),
        contacts=mac_fixture.contacts,
        chat_store=store,
        sender=MessageSender(
            store,
            send_backend="applescript",
            runner=runner,
            confirm_timeout_s=0.1,
            poll_interval_s=0.05,
        ),
    )
    async with Client(server) as client:
        found = _payload(await client.call_tool("contacts_search", {"query": "jared"}))
        assert found["contacts"][0]["id"] == JARED_ID

        got = _payload(await client.call_tool("contacts_get", {"id": JARED_ID}))
        assert got["display_name"] == "Jared Dunn"

        threads = _payload(await client.call_tool("messages_threads", {"limit": 3}))
        assert threads["count"] == 3

        convo = _payload(await client.call_tool("messages_read", {"chat": JARED_ID, "limit": 2}))
        assert convo["has_more"] is True

        sent = _payload(await client.call_tool("messages_send", {"to": JARED_ID, "text": "hey"}))
        assert sent["to"] == "+14155550101"
        assert sent["backend"] == "applescript"
        assert sent["status"] == "unconfirmed"
        assert len(calls) == 1

        ambiguous = await client.call_tool("messages_send", {"to": "SRC-A:3", "text": "hey"})
        assert ambiguous.is_error is True
        assert len(_payload(ambiguous)["options"]) == 2
        assert len(calls) == 1

        missing = await client.call_tool("contacts_get", {"id": "nope"})
        assert missing.is_error is True
        empty = await client.call_tool("messages_send", {"to": "", "text": "hey"})
        assert empty.is_error is True
