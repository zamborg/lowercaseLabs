"""Unit/shell tests for mac-mcp/install.sh (standalone vs --zos mode, templates, migration notes)."""

from __future__ import annotations

import os
import plistlib
import stat
import subprocess
from pathlib import Path

MAC_MCP_DIR = Path(__file__).resolve().parents[1]
INSTALL_SH = MAC_MCP_DIR / "install.sh"


def _base_env(tmp_path: Path) -> tuple[dict[str, str], Path, Path, Path]:
    fake_home = tmp_path / "home"
    install_dir = fake_home / ".mac-mcp"
    launch_agents = fake_home / "Library" / "LaunchAgents"
    log_dir = fake_home / "Library" / "Logs"
    fake_tmux = tmp_path / "bin" / "tmux"
    fake_tmux.parent.mkdir(parents=True, exist_ok=True)
    fake_tmux.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_tmux.chmod(0o755)
    env = {
        "HOME": str(fake_home),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "MAC_MCP_INSTALL_DIR": str(install_dir),
        "MAC_MCP_LAUNCH_AGENTS": str(launch_agents),
        "MAC_MCP_LOG_DIR": str(log_dir),
        "MAC_MCP_TMUX_BIN": str(fake_tmux),
        "MAC_MCP_SKIP_INSTALL": "1",
    }
    return env, install_dir, launch_agents, fake_tmux


def test_install_sh_syntax_and_executable() -> None:
    assert INSTALL_SH.is_file()
    assert os.access(INSTALL_SH, os.X_OK)
    res = subprocess.run(["bash", "-n", str(INSTALL_SH)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_install_sh_standalone_mode_prints_client_config_and_terminal_tcc(tmp_path: Path) -> None:
    env, install_dir, launch_agents, fake_tmux = _base_env(tmp_path)
    res = subprocess.run(["bash", str(INSTALL_SH)], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "claude mcp add mac --" in res.stdout
    assert "codex mcp add mac --" in res.stdout
    assert f"--tmux-bin {fake_tmux}" in res.stdout
    assert "parent terminal app's TCC permissions" in res.stdout
    assert not (launch_agents / "dev.lowercaselabs.mac-mcp.plist").exists()
    assert not (install_dir / "zos-device.toml").exists()
    assert stat.S_IMODE(install_dir.stat().st_mode) == 0o700


def test_install_sh_zos_mode_renders_plist_placeholder_config_and_migration_note(tmp_path: Path) -> None:
    env, install_dir, launch_agents, fake_tmux = _base_env(tmp_path)
    # Seed a legacy com.zos.actuator plist to test detection without removal
    launch_agents.mkdir(parents=True, exist_ok=True)
    legacy_actuator = launch_agents / "com.zos.actuator.plist"
    legacy_actuator.write_text("<plist/>", encoding="utf-8")
    legacy_tmux = launch_agents / "com.zos.tmux.plist"
    legacy_tmux.write_text("<plist/>", encoding="utf-8")

    res = subprocess.run(["bash", str(INSTALL_SH), "--zos"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Rendered LaunchAgent plist
    plist_path = launch_agents / "dev.lowercaselabs.mac-mcp.plist"
    assert plist_path.is_file()
    plist = plistlib.loads(plist_path.read_bytes())
    assert plist["Label"] == "dev.lowercaselabs.mac-mcp"
    argv = plist["ProgramArguments"]
    assert argv[0] == str(install_dir / "venv" / "bin" / "zos-device")
    assert argv[1:4] == ["--config", str(install_dir / "zos-device.toml"), "--"]
    assert argv[4:7] == [str(install_dir / "venv" / "bin" / "python"), "-m", "mac_mcp"]
    assert "--tmux-bin" in argv and argv[argv.index("--tmux-bin") + 1] == str(fake_tmux)
    assert plist["EnvironmentVariables"]["PATH"].startswith(f"{fake_tmux.parent}:")

    # Config template with placeholder token, mode 0600, never overwritten on re-run
    cfg_path = install_dir / "zos-device.toml"
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600
    cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "REPLACE_WITH_ZOS_DEVICE_TOKEN" in cfg_text
    assert "zos_a_" not in cfg_text

    # Migration steps printed and legacy plists left completely untouched
    assert "legacy com.zos.actuator LaunchAgent detected" in res.stdout
    assert "launchctl bootout" in res.stdout
    assert "Always Allow" in res.stdout
    assert legacy_actuator.is_file() and legacy_actuator.read_text(encoding="utf-8") == "<plist/>"
    assert legacy_tmux.is_file() and legacy_tmux.read_text(encoding="utf-8") == "<plist/>"

    # Unknown flags rejected cleanly
    bad = subprocess.run(["bash", str(INSTALL_SH), "--bogus"], env=env, capture_output=True, text=True)
    assert bad.returncode == 2
