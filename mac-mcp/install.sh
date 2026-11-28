#!/usr/bin/env bash
set -euo pipefail

# Install mac-mcp (standalone macOS stdio MCP server for Contacts, Messages, and tmux shell)
# into ~/.mac-mcp with a dedicated Python 3.12 interpreter and venv.
#
# Modes:
#   ./install.sh                  Standalone stdio mode (Claude Code, Codex, Claude Desktop)
#   ./install.sh --zos            Also install zos-device into the same ~/.mac-mcp/venv and
#                                 render LaunchAgent dev.lowercaselabs.mac-mcp
#   ./install.sh --upgrade-python Refresh ~/.mac-mcp/python from uv's Python 3.12
#                                 (requires re-granting Full Disk Access afterward)

ZOS_MODE=false
UPGRADE_PYTHON=false
ZOS_DEVICE_SRC_ARG=""

usage() {
  cat <<'EOF'
Usage: install.sh [--zos] [--upgrade-python] [--zos-device-src <path>]

Options:
  --zos                   Install zos-device into ~/.mac-mcp/venv, create ~/.mac-mcp/zos-device.toml,
                          and install LaunchAgent dev.lowercaselabs.mac-mcp
  --upgrade-python        Refresh ~/.mac-mcp/python from uv's Python 3.12 (requires re-granting FDA)
  --zos-device-src <path> Path to zos/device package (default: ../zos/device)
  -h, --help              Show usage
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --zos)
      ZOS_MODE=true
      shift 1
      ;;
    --upgrade-python)
      UPGRADE_PYTHON=true
      shift 1
      ;;
    --zos-device-src)
      if [ "$#" -lt 2 ]; then
        echo "Error: --zos-device-src requires a path argument" >&2
        exit 2
      fi
      ZOS_DEVICE_SRC_ARG="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MAC_MCP_SRC="${SCRIPT_DIR}"
ZOS_DEVICE_SRC="${ZOS_DEVICE_SRC_ARG:-${REPO_ROOT}/zos/device}"

INSTALL_DIR="${MAC_MCP_INSTALL_DIR:-${HOME}/.mac-mcp}"
PYTHON_DIR="${INSTALL_DIR}/python"
DEDICATED_PY="${PYTHON_DIR}/bin/python3.12"
VENV_DIR="${INSTALL_DIR}/venv"
LAUNCH_AGENTS="${MAC_MCP_LAUNCH_AGENTS:-${HOME}/Library/LaunchAgents}"
LOG_DIR="${MAC_MCP_LOG_DIR:-${HOME}/Library/Logs}"
SKIP_INSTALL="${MAC_MCP_SKIP_INSTALL:-0}"

resolve_tmux() {
  if [ -n "${MAC_MCP_TMUX_BIN:-}" ]; then
    printf "%s" "${MAC_MCP_TMUX_BIN}"
    return 0
  fi
  local found=""
  if found="$(command -v tmux 2>/dev/null || true)" && [ -n "${found}" ] && [ -x "${found}" ]; then
    printf "%s" "${found}"
    return 0
  fi
  for candidate in /opt/homebrew/bin/tmux /usr/local/bin/tmux; do
    if [ -x "${candidate}" ]; then
      printf "%s" "${candidate}"
      return 0
    fi
  done
  printf "%s" "/opt/homebrew/bin/tmux"
}

TMUX_BIN="$(resolve_tmux)"
TMUX_DIR="$(dirname "${TMUX_BIN}")"

echo "==> Installing mac-mcp into ${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}"
chmod 700 "${INSTALL_DIR}"

if [ ! -x "${TMUX_BIN}" ]; then
  echo "Warning: tmux was not found at ${TMUX_BIN}. Install tmux via 'brew install tmux' for shell_run." >&2
fi

if [ "${SKIP_INSTALL}" != "1" ]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv is required. Install via: brew install uv" >&2
    exit 1
  fi

  # Provision a dedicated copy of uv's CPython 3.12 so macOS Full Disk Access is
  # scoped strictly to mac-mcp (never uv's shared Python binary).
  if [ ! -x "${DEDICATED_PY}" ] || [ "${UPGRADE_PYTHON}" = true ]; then
    echo "==> Provisioning dedicated Python 3.12 at ${PYTHON_DIR}"
    uv python install 3.12
    SRC_PY="$(uv python find 3.12)"
    SRC_PY_REAL="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${SRC_PY}")"
    SRC_PY_DIR="$(dirname "$(dirname "${SRC_PY_REAL}")")"

    TMP_PY_DIR="${INSTALL_DIR}/.python.tmp.$$"
    rm -rf "${TMP_PY_DIR}"
    cp -a "${SRC_PY_DIR}" "${TMP_PY_DIR}"
    rm -rf "${PYTHON_DIR}"
    mv "${TMP_PY_DIR}" "${PYTHON_DIR}"
  fi

  uv venv --python "${DEDICATED_PY}" "${VENV_DIR}" --allow-existing
  if [ "${ZOS_MODE}" = true ]; then
    if [ ! -d "${ZOS_DEVICE_SRC}" ]; then
      echo "Error: zos-device source directory not found at ${ZOS_DEVICE_SRC}." >&2
      echo "Pass --zos-device-src /path/to/lowercaseLabs/zos/device." >&2
      exit 1
    fi
    uv pip install --python "${VENV_DIR}/bin/python" --upgrade "${MAC_MCP_SRC}" "${ZOS_DEVICE_SRC}"
  else
    uv pip install --python "${VENV_DIR}/bin/python" --upgrade "${MAC_MCP_SRC}"
  fi
fi

if [ -e "${VENV_DIR}/bin/python" ]; then
  RESOLVED_PYTHON="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${VENV_DIR}/bin/python")"
else
  RESOLVED_PYTHON="${DEDICATED_PY}"
fi

if [ "${ZOS_MODE}" = true ]; then
  mkdir -p "${LAUNCH_AGENTS}" "${LOG_DIR}"
  PLIST_DST="${LAUNCH_AGENTS}/dev.lowercaselabs.mac-mcp.plist"
  sed \
    -e "s|{{INSTALL_DIR}}|${INSTALL_DIR}|g" \
    -e "s|{{LOG_DIR}}|${LOG_DIR}|g" \
    -e "s|{{TMUX_BIN}}|${TMUX_BIN}|g" \
    -e "s|{{TMUX_DIR}}|${TMUX_DIR}|g" \
    "${SCRIPT_DIR}/launchd/dev.lowercaselabs.mac-mcp.plist" > "${PLIST_DST}"

  CONFIG_DST="${INSTALL_DIR}/zos-device.toml"
  if [ ! -f "${CONFIG_DST}" ]; then
    cp "${SCRIPT_DIR}/launchd/zos-device.toml.example" "${CONFIG_DST}"
    chmod 600 "${CONFIG_DST}"
    echo "==> Created template ${CONFIG_DST} (chmod 600; fill in url and token before loading)"
  fi

  echo ""
  echo "==> Installed LaunchAgent:"
  echo "    - ${PLIST_DST}"
  echo "    - Config: ${CONFIG_DST}"
  echo "    - tmux:   ${TMUX_BIN} (session created lazily on first shell_run)"
  echo ""
  echo "==> IMPORTANT: Grant macOS permissions:"
  echo "    1. Full Disk Access (reading Messages & Contacts):"
  echo "       System Settings -> Privacy & Security -> Full Disk Access -> add:"
  echo "       ${RESOLVED_PYTHON}"
  echo "       (Both zos-device and mac-mcp run on this single dedicated interpreter;"
  echo "        re-grant only if you pass --upgrade-python.)"
  echo "    2. Shortcuts privacy prompt (recommended for 1:1 messages_send):"
  echo "       Import mac-mcp/shortcuts/Mac MCP Send Message.shortcut (or keep existing 'ZOS Send Message')."
  echo "       On the first send, click 'Always Allow' when Shortcuts prompts."
  echo "    3. Automation -> Messages (only needed for group chats / AppleScript backend):"
  echo "       System Settings -> Privacy & Security -> Automation -> python3.12 -> Messages"
  echo ""
  echo "==> To start the LaunchAgent (after putting url and token in ${CONFIG_DST}):"
  echo "    launchctl bootstrap gui/$(id -u) ${PLIST_DST} || true"
else
  echo ""
  echo "==> Installed standalone mac-mcp:"
  echo "    - Binary: ${VENV_DIR}/bin/mac-mcp"
  echo "    - tmux:   ${TMUX_BIN} (session created lazily on first shell_run)"
  echo ""
  echo "==> Connect a local MCP client:"
  echo "    Claude Code:"
  echo "      claude mcp add mac -- ${VENV_DIR}/bin/mac-mcp --tmux-bin ${TMUX_BIN}"
  echo "    Codex:"
  echo "      codex mcp add mac -- ${VENV_DIR}/bin/mac-mcp --tmux-bin ${TMUX_BIN}"
  echo ""
  echo "==> IMPORTANT (macOS Full Disk Access for standalone stdio mode):"
  echo "    A stdio MCP server spawned by Claude Code, Codex, or another CLI inherits"
  echo "    the parent terminal app's TCC permissions. Grant Full Disk Access to your"
  echo "    terminal app (or Claude Desktop) in:"
  echo "    System Settings -> Privacy & Security -> Full Disk Access"
  echo "    For 1:1 messages_send via Shortcuts, import:"
  echo "    ${SCRIPT_DIR}/shortcuts/Mac MCP Send Message.shortcut"
fi

# Detect legacy com.zos.actuator LaunchAgent and print manual migration steps (never removes it).
OLD_ACTUATOR="${LAUNCH_AGENTS}/com.zos.actuator.plist"
OLD_TMUX="${LAUNCH_AGENTS}/com.zos.tmux.plist"
if [ -e "${OLD_ACTUATOR}" ] || [ -e "${OLD_TMUX}" ]; then
  echo ""
  echo "==> Migration note: legacy com.zos.actuator LaunchAgent detected in ${LAUNCH_AGENTS}."
  echo "    This installer does NOT remove or stop it. When ready to switch over:"
  echo "    1. Boot out the old agent(s):"
  echo "       launchctl bootout gui/$(id -u)/com.zos.actuator || true"
  if [ -e "${OLD_TMUX}" ]; then
    echo "       launchctl bootout gui/$(id -u)/com.zos.tmux || true"
  fi
  echo "    2. Remove the old plist(s):"
  echo "       rm -f ${OLD_ACTUATOR} ${OLD_TMUX}"
  echo "    3. Copy your url and token into ${INSTALL_DIR}/zos-device.toml (chmod 600)."
  echo "    4. Grant Full Disk Access to the new interpreter:"
  echo "       ${RESOLVED_PYTHON}"
  echo "    5. Start the new agent:"
  echo "       launchctl bootstrap gui/$(id -u) ${LAUNCH_AGENTS}/dev.lowercaselabs.mac-mcp.plist"
  echo "    6. Re-check Shortcuts 'Always Allow' on the first send (an existing 'ZOS Send Message'"
  echo "       Shortcut keeps working automatically, or rename/import 'Mac MCP Send Message')."
fi
