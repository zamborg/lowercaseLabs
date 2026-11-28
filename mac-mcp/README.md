# mac-mcp

Standalone macOS stdio MCP server (`v0.4.0`) for **Contacts**, **iMessage/SMS** (read, search,
and send), and a **persistent local tmux shell**.

Use it directly with any local stdio MCP client (Claude Code, Codex, Claude Desktop), or
connect it to a remote [ZOS](../zos/DEVICES.md) host through `zos-device` (`./install.sh --zos`).

## Prerequisites

- macOS 13+
- [`uv`](https://docs.astral.sh/uv/) (`brew install uv`)
- **`tmux`** (`brew install tmux`) — required by `shell_run`. `mac-mcp` lazily creates its own
  isolated tmux server/session (`tmux -L mac-mcp -f /dev/null new-session -d -s mac-mcp`) on the
  first `shell_run` call, using the absolute `tmux` binary path resolved at install time so it
  works even under `launchd`'s minimal `PATH`.

## Install

### Standalone mode (Claude Code, Codex, Claude Desktop)

```bash
cd mac-mcp
./install.sh
```

This provisions a dedicated Python 3.12 interpreter and venv at `~/.mac-mcp/` and prints the
client registration commands:

```bash
# Claude Code
claude mcp add mac -- ~/.mac-mcp/venv/bin/mac-mcp --tmux-bin /opt/homebrew/bin/tmux

# Codex
codex mcp add mac -- ~/.mac-mcp/venv/bin/mac-mcp --tmux-bin /opt/homebrew/bin/tmux
```

### Remote ZOS bridge mode (`--zos`)

To expose `mac-mcp` as the `mac` device on a ZOS host (tools appear as `mac_*`):

```bash
cd mac-mcp
./install.sh --zos
```

This installs both `mac-mcp` and `zos-device` (from `../zos/device`) into the **same**
`~/.mac-mcp/venv`, writes a `0600` `~/.mac-mcp/zos-device.toml` template, and installs the
LaunchAgent `dev.lowercaselabs.mac-mcp` (`~/Library/LaunchAgents/dev.lowercaselabs.mac-mcp.plist`).

## Tools

| Tool | Annotations | Notes |
|---|---|---|
| `contacts_search(query, limit=10)` | `readOnlyHint: true` | Fuzzy search over name, nickname, org, or exact phone/email. |
| `contacts_get(id)` | `readOnlyHint: true` | One contact with all labeled phones and emails. |
| `messages_threads(limit=20, since?, query?)` | `readOnlyHint: true` | Recent conversations, newest first, with `chat_id` and unread counts. |
| `messages_read(chat, limit=50, before?)` | `readOnlyHint: true` | Chronological conversation; 1:1 chats for a contact are merged. |
| `messages_search(query, handle?, since?, limit=20)` | `readOnlyHint: true` | Incremental FTS5 search over `chat.db` (returns `chat_id`). |
| `messages_send(to, text)` | no `readOnlyHint` (`openWorldHint: true`) | Sends via Shortcuts (1:1) or AppleScript (fallback/group chats); confirms in `chat.db`. |
| `shell_run(command, timeout_s, reset)` | `readOnlyHint: false`, `openWorldHint: true` | Runs commands in persistent `tmux -L mac-mcp` session (lazy start). |

*(When bridged to ZOS under slug `mac`, tools appear as `mac_contacts_search`, …, `mac_messages_send`, `mac_shell_run`, with read-only tools at `read` tier and `messages_send`/`shell_run` at `external` approval tier.)*

**Texting someone by name:** `contacts_search` → (optionally `messages_threads` /
`messages_read` for context) → `messages_send`.

- **Contact ids** are the AddressBook `ZUNIQUEID` (or `<source>:<pk>` when absent). Phone
  and email labels are cleaned (`_$!<Mobile>!$_` → `mobile`; custom labels kept).
- **Chat ids** are `chat.guid` values (`iMessage;-;+14155550101`, `iMessage;+;chat123…`).
- **`messages_send(to, text)`**:
  - `to` is a phone, an email, a `chat_id` (required for group chats), or a contact id. Display
    names are rejected; resolve them with `contacts_search` first.
  - For a contact with multiple handles, the handle from the most recent 1:1 conversation wins.
    If there is no history or a tie, an error lists the options and sends nothing.
  - Text is capped at 4000 characters; empty `to`/`text` are rejected.
  - Polls `chat.db` (~5 s) after sending and returns `status: "sent"` (with `chat_id`,
    `message_id`, `backend`) or `"unconfirmed"` with a note.

## Send backends (`send_backend = "auto" | "shortcuts" | "applescript"`)

Default is `send_backend = "auto"` (configurable in TOML or via `--send-backend`).

1. **Shortcuts (recommended for 1:1 handles):**
   - Runs `/usr/bin/shortcuts run "<shortcut>" --input-path <tmp.json>` with a private `0600`
     temp file containing `{"to": "<handle>", "text": "<message>"}` (deleted right afterwards;
     never logged).
   - Runs inside Apple's own Shortcuts app, avoiding macOS Automation → Messages issues on
     launchd-spawned Python binaries.
   - **Shortcut name & compatibility:** Defaults to **`Mac MCP Send Message`**. If
     `shortcut_name` is not explicitly set and `Mac MCP Send Message` is not found, `mac-mcp`
     automatically falls back to the legacy **`ZOS Send Message`** Shortcut so existing setups
     keep working. You can also set `shortcut_name = "..."` in config or `--shortcut-name`.
   - On the first send, click **Always Allow** on Shortcuts' privacy prompt.
2. **AppleScript (`osascript` → Messages.app):**
   - Required for **group chats** (and any explicit `chat_id` target), because Shortcuts' Send
     Message action cannot address a chat by id.
   - Passes recipient and text strictly via `on run argv` (never interpolated into script
     source); tries iMessage first, then SMS.

### Installing the `Mac MCP Send Message` Shortcut

**Option A — Import the signed `.shortcut` file (fastest):**

1. Double-click [`shortcuts/Mac MCP Send Message.shortcut`](shortcuts/Mac%20MCP%20Send%20Message.shortcut)
   (signed offline with `shortcuts sign --mode anyone` from the committed XML source
   [`shortcuts/Mac MCP Send Message.plist`](shortcuts/Mac%20MCP%20Send%20Message.plist);
   contains zero personal data).
2. Click **Add Shortcut** in Shortcuts.app, keeping the exact name **`Mac MCP Send Message`**.
   *(If you already installed the legacy `ZOS Send Message` Shortcut, you can either keep it as
   is or rename it to `Mac MCP Send Message` in Shortcuts.app.)*
3. On your first `messages_send` call, click **Always Allow** when Shortcuts prompts.

**Option B — Build it manually in Shortcuts.app (fallback):**

1. Open **Shortcuts.app** and create a new shortcut named **`Mac MCP Send Message`**.
2. Add action **Get Dictionary from Input** — set input to **Shortcut Input**.
3. Add action **Get Dictionary Value** — *Get* **Value** for key **`to`** in **Dictionary**
   (output of step 2).
4. Add action **Get Dictionary Value** — *Get* **Value** for key **`text`** in **Dictionary**
   (output of step 2).
5. Add action **Send Message**:
   - Set **Message** to the Dictionary Value from step 4 (`text`).
   - Set **Recipients** to the Dictionary Value from step 3 (`to`) (right-click Recipients →
     *Select Magic Variable* → Dictionary Value).
   - Expand the disclosure arrow and turn **Show When Run** **OFF**.

## macOS permissions (TCC) — how attribution works

`mac-mcp` never tries to bypass TCC. How macOS attributes **Full Disk Access** (required for
reading `~/Library/Messages/chat.db` and `~/Library/Application Support/AddressBook`) depends on
how `mac-mcp` is launched:

- **Standalone stdio mode (Claude Code, Codex, Claude Desktop):** macOS traces TCC
  responsibility up the process tree to the GUI host app (your terminal app — Terminal.app,
  iTerm2, Ghostty, etc. — or Claude Desktop). Grant **Full Disk Access** to that terminal or
  host app in **System Settings → Privacy & Security → Full Disk Access**.
- **LaunchAgent mode (`./install.sh --zos`):** For a `launchd`-spawned job without
  `responsibility_spawnattrs_setdisclaim`, macOS attributes TCC to the LaunchAgent's own
  executable and child processes inherit that responsible process. Because `./install.sh --zos`
  installs both `zos-device` and `mac-mcp` into the **same** `~/.mac-mcp/venv` backed by a
  dedicated CPython 3.12 copy at `~/.mac-mcp/python/bin/python3.12`, **both** the LaunchAgent
  process and its child MCP server execute the exact same dedicated binary. You grant Full Disk
  Access once to `~/.mac-mcp/python/bin/python3.12` (never to `uv`'s shared Python), and normal
  package upgrades preserve that binary and its FDA grant (unless `--upgrade-python` is passed).
- **Shortcuts prompt:** Triggered automatically on the first 1:1 `messages_send`; click
  **Always Allow**.
- **Automation → Messages:** Only needed for group chats / AppleScript fallback
  (**System Settings → Privacy & Security → Automation**).

## Configuration

`--config` TOML (or CLI flags) keys:
- `chat_db_path` (default `~/Library/Messages/chat.db`)
- `index_db_path` (default `~/.mac-mcp/messages.db`)
- `addressbook_root` (default `~/Library/Application Support/AddressBook`)
- `tmux_socket` (default `mac-mcp`), `tmux_session` (default `mac-mcp`), `tmux_bin` (absolute path)
- `send_backend` (`auto` | `shortcuts` | `applescript`, default `auto`)
- `shortcut_name` (default `Mac MCP Send Message`, auto-falls back to `ZOS Send Message` when unset)

## Development

```bash
cd mac-mcp
uv sync --frozen
uv run ruff check
uv run pytest
```

Tests use synthetic fixture databases (`tests/conftest.py`) and autouse guards preventing real
AddressBook reads, `shortcuts`, or `osascript` sends.
