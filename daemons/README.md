# Daemons

A macOS menu bar app for the CLI services you want to keep running while you’re logged in. Click the lightning icon to see which services are running, start or stop one, restart it with an updated definition, or find its logs. The same menu shows mounted volumes and lets you open, unmount, or eject them.

## Install

Run `./install.sh` from this folder on macOS 13 or later with the Xcode command line tools installed. The script builds and opens `~/Applications/Daemons.app` and registers it to open on login. A fresh install puts a stopped example service in `~/.daemons` so you can try the controls.

## Add a CLI service

Create a JSON file such as `~/.daemons/dev-server.json`. Use a lowercase filename with letters, numbers, hyphens, or underscores, starting with a letter or number.

```json
{
  "name": "Dev Server",
  "command": ["/opt/homebrew/bin/uv", "run", "python", "-m", "http.server", "8000", "--bind", "127.0.0.1"],
  "workingDirectory": "~/projects/my-project",
  "environment": {"PYTHONUNBUFFERED": "1"},
  "startAtLogin": false,
  "restartOnFailure": false
}
```

Only `command` is required. Its first entry is the executable path and each additional entry is one argument. Use the CLI’s foreground mode and an absolute path or a `~/` path for the executable. The working directory is your home folder by default. Daemons sets a standard PATH that includes Homebrew and `~/.local/bin`. Add any service-specific variables in `environment` or use a wrapper that retrieves credentials and then uses `exec` to run the service. Shell startup files aren’t loaded. For a command already running in a terminal, stop the terminal copy before starting it from Daemons.

Use **Start at Login** in the service’s submenu to run it automatically next time you log in. **Stop** unloads the service for the current session. Services keep running when you quit the menu bar app and macOS stops them on logout. Set `restartOnFailure` to `true` to have macOS retry a service that exits unsuccessfully. The menu reports process status, and stdout and stderr are captured separately under `~/.daemons/logs`.

## Show an existing LaunchAgent

To show and control a LaunchAgent installed outside Daemons without modifying its plist, create a definition in `~/.daemons/` (for example `~/.daemons/example-agent.json`) with `launchdLabel` instead of `command`:

```json
{
  "name": "Example Agent",
  "launchdLabel": "com.example.agent"
}
```

Daemons looks up `~/Library/LaunchAgents/<launchdLabel>.plist` (which must be a regular file, not a symlink) and reads it only to display its `RunAtLoad` setting and log paths (`StandardOutPath` / `StandardErrorPath`). It never edits, moves, or deletes the plist. **Start** bootstraps or kickstarts the agent, **Restart** runs `launchctl kickstart -k`, and **Stop** unloads it until the next login or **Start**.

Set `"readOnly": true` to monitor status and view logs while hiding **Start**, **Restart**, and **Stop**. Removing the JSON definition removes the row from the menu without affecting the LaunchAgent.
