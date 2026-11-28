"""Real tmux integration and lazy-start unit tests for TmuxShellRunner (`shell_run`)."""

from __future__ import annotations

import asyncio
import shutil
import uuid
from pathlib import Path
from typing import Any

import pytest

from mac_mcp.shell import TmuxShellRunner, cap_output_bytes, resolve_tmux_bin


async def _kill_tmux_server(socket_name: str, tmux_bin: str = "tmux") -> None:
    proc = await asyncio.create_subprocess_exec(
        tmux_bin,
        "-L",
        socket_name,
        "kill-server",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await proc.communicate()


def test_cap_output_bytes_head_and_tail() -> None:
    small = b"hello world"
    out, trunc = cap_output_bytes(small, max_bytes=100)
    assert out == "hello world" and trunc is False

    big = (b"A" * 20000) + (b"B" * 20000)
    out2, trunc2 = cap_output_bytes(big, max_bytes=32 * 1024)
    assert trunc2 is True
    assert out2.startswith("A" * 100)
    assert out2.endswith("B" * 100)
    assert "truncated" in out2


def test_resolve_tmux_bin_explicit_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert resolve_tmux_bin("/opt/custom/bin/tmux") == "/opt/custom/bin/tmux"
    fake_tmux = tmp_path / "tmux"
    fake_tmux.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_tmux.chmod(0o755)
    monkeypatch.setattr("mac_mcp.shell.shutil.which", lambda _name: None)
    monkeypatch.setattr("mac_mcp.shell._COMMON_TMUX_PATHS", (str(fake_tmux),))
    assert resolve_tmux_bin(None) == str(fake_tmux)


async def test_tmux_lazy_creation_uses_absolute_tmux_bin_and_null_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When tmux session doesn't exist yet, _ensure_session creates it lazily with absolute tmux_bin and -f /dev/null."""
    calls: list[list[str]] = []

    class _FakeProc:
        def __init__(self, rc: int, out: bytes = b"", err: bytes = b"") -> None:
            self.returncode = rc
            self._out = out
            self._err = err

        async def communicate(self) -> tuple[bytes, bytes]:
            return self._out, self._err

    async def fake_exec(*argv: Any, **_kwargs: Any) -> _FakeProc:
        args = [str(a) for a in argv]
        calls.append(args)
        if "has-session" in args:
            return _FakeProc(1)  # not running yet
        if "new-session" in args:
            return _FakeProc(0)
        if "display-message" in args:
            return _FakeProc(0, out=b"zsh\n")
        return _FakeProc(0)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    runner = TmuxShellRunner(
        socket_name="mac-mcp-lazy",
        session_name="mac-mcp",
        tmux_bin="/opt/homebrew/bin/tmux",
        temp_root=tmp_path,
    )
    created = await runner._ensure_session()
    assert created is True
    assert calls[0] == ["/opt/homebrew/bin/tmux", "-L", "mac-mcp-lazy", "has-session", "-t", "mac-mcp"]
    assert calls[1] == [
        "/opt/homebrew/bin/tmux",
        "-L",
        "mac-mcp-lazy",
        "-f",
        "/dev/null",
        "new-session",
        "-d",
        "-s",
        "mac-mcp",
        "-x",
        "200",
        "-y",
        "50",
        "/bin/zsh",
        "-f",
    ]

    # Missing tmux binary raises a clear install error
    async def missing_exec(*argv: Any, **_kwargs: Any) -> _FakeProc:
        raise FileNotFoundError(2, "No such file", str(argv[0]))

    monkeypatch.setattr(asyncio, "create_subprocess_exec", missing_exec)
    bad = TmuxShellRunner(tmux_bin="/nonexistent/tmux", temp_root=tmp_path)
    with pytest.raises(RuntimeError, match="brew install tmux"):
        await bad._ensure_session()


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux binary not installed")
@pytest.mark.skipif(not Path("/bin/zsh").exists(), reason="mac-mcp shell uses macOS /bin/zsh")
async def test_tmux_shell_persistence_hazards_busy_reset_exit_and_cap(tmp_path: Path) -> None:
    tmux_abs = resolve_tmux_bin()
    sock = f"mac-mcp-test-{uuid.uuid4().hex[:8]}"
    runner = TmuxShellRunner(
        socket_name=sock,
        session_name="mac-mcp",
        tmux_bin=tmux_abs,
        temp_root=tmp_path / "tmp",
    )
    try:
        sub = tmp_path / "workdir"
        sub.mkdir()
        r1 = await runner.run(
            f"cd {sub}\nexport MAC_MCP_TEST_VAR='hello! \"world\"'\necho \"$MAC_MCP_TEST_VAR\"\n"
        )
        assert r1["ok"] is True
        assert r1["exit_code"] == 0
        assert 'hello! "world"' in r1["output"]

        r2 = await runner.run("pwd; echo $MAC_MCP_TEST_VAR")
        assert r2["ok"] is True
        assert r2["exit_code"] == 0
        assert str(sub.resolve()) in r2["output"] or sub.name in r2["output"]
        assert 'hello! "world"' in r2["output"]

        r_fail = await runner.run("echo boom; false")
        assert r_fail["ok"] is True
        assert r_fail["exit_code"] == 1
        assert "boom" in r_fail["output"]

        r_big = await runner.run("python3 -c \"print('H' * 20000 + 'T' * 20000)\"")
        assert r_big["ok"] is True
        assert r_big["truncated"] is True
        assert "truncated" in r_big["output"]

        r_to = await runner.run("sleep 10", timeout_s=1)
        assert r_to["ok"] is False
        assert r_to["timed_out"] is True

        r_busy = await runner.run("echo should-not-run")
        assert r_busy["ok"] is False
        assert r_busy["error_code"] == "PANE_BUSY"

        r_reset = await runner.run("echo recovered", reset=True)
        assert r_reset["ok"] is True
        assert r_reset["exit_code"] == 0
        assert "recovered" in r_reset["output"]

        r_exit = await runner.run("echo bye; exit")
        assert r_exit["ok"] is True
        assert r_exit["pane_recreated"] is True

        r_after = await runner.run("echo alive-again")
        assert r_after["ok"] is True
        assert r_after["exit_code"] == 0
        assert "alive-again" in r_after["output"]
    finally:
        await _kill_tmux_server(sock, tmux_abs)
