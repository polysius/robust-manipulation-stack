# pstack in Claude Code

pstack skills use Cursor names. In Claude Code, read this file once per session, then map each Cursor name in a skill with the tables below. `<pstack>` means the folder that holds `skills/` and `docs/`. If a Cursor field has no row, drop it and say so. Never pass a field or value the tool schema rejects.

In this repository pstack is copied into the `.claude/` folder instead of installed as a plugin, so that cloud sessions get it from the clone. That makes `<pstack>` the repository's `.claude/` folder. Skills and agents load as project skills and agents, so their names have no `pstack:` prefix. The repository's `.claude/settings.json` turns off the `pstack@pstack-local` plugin, so local sessions use this copy too. There is no `plugin.json` here, so a step that looks for the plugin folder by its manifest finds nothing: use `.claude/` and pass absolute paths under it.

## Tools

| Cursor | Claude Code |
| --- | --- |
| `Task` | `Agent` |
| `AskQuestion` | `AskUserQuestion`. In `-p` mode it is absent, so ask in plain text. |
| Open a todolist, or copy steps into the todolist tool | Use `TodoWrite` if the session offers it. Otherwise keep the list in your reply and update it at each phase. |
| Run another pstack skill (`/name` or "the **name** skill") | `Read` `<pstack>/skills/<name>/SKILL.md` and follow it. The `Skill` tool refuses most pstack skills. When you tell the user to type it, write `/<name>`. |
| `Grep`, `Glob` | `Bash` with `rg` when the session has no `Grep` or `Glob`. |

## Subagent fields

| Cursor | Claude Code |
| --- | --- |
| `subagent_type: generalPurpose` | `subagent_type: "general-purpose"` |
| `poteto-agent`, `comment-sicko` | `poteto-agent`, `comment-sicko`, defined in `.claude/agents/` |
| The `model:` line in `poteto-agent`'s file | Pass `model` and `effort` on every `Agent` call that spawns `poteto-agent`, mapped with the Models table. |
| `readonly: true` | `subagent_type: "Explore"` when the work is reading and searching. This repository's `.claude/agents/Explore.md` has no `Bash`, so when the readonly agent must run commands such as `git diff` or tests, use `general-purpose`, say "do not edit files" in the brief, and check `git status` afterward. |
| `readonly: false` | `general-purpose`. It keeps the session's MCP servers. |
| `environment: "cloud"` | `isolation: "worktree"`. Name the branch or commit the worker checks out. |
| `environment: "local"` | Omit. |
| `cloud_base_branch: <b>` | Tell the worker to check out `<b>` first. |
| `run_in_background: true` | Omit. Subagents run in the background by default and notify you when they finish. |
| `resume` | Spawn a new agent and paste the earlier result into its brief. |
| `file_attachments` | List the paths in the brief. |

## Models

| Cursor | Claude Code |
| --- | --- |
| `claude-<family>-<version>-<effort>[-fast]`, such as `claude-opus-5-5-xhigh` | `model: "opus"` and `effort: "xhigh"`. `model` takes only `opus`, `sonnet`, `haiku`. Fable is not available here, so any `claude-fable-*` slug becomes `opus`. Drop `-fast`. |
| A `gemini-*` or other non-Claude slug | Omit `model` so the agent runs on the session model, and say so. |
| `auto` or `inherit-parent` | Omit `model`. |
| The `pstack-models.mdc` rule, `~/.cursor/rules/pstack-models.mdc` | `.claude/rules/pstack-models.md` in this repository. Claude Code loads it into every new session, so its role lines are already in context. If they are not, read the file. If the file or the role's line is missing, use the skill's default slug. |
| A role value `<model> <effort>`, such as `opus high` | `model: "opus"` and `effort: "high"`. |

## setup-pstack

Claude Code loads every `.md` file in the project's `.claude/rules/` into each new session, so `setup-pstack` writes its rule to `.claude/rules/pstack-models.md` in this repository. Follow its steps with these changes:

- Detect. The detected models are the `model` values that the `Agent` tool schema lists, each with an effort from its `effort` values. Write a real model as `<model> <effort>`, such as `opus xhigh`. The effort is the last token, so the budget step works as written.
- Defaults. Map each default slug with the rows above: `claude-opus-5-5-xhigh-fast` is `opus xhigh`, `claude-opus-5-5-high-fast` is `opus high`, `claude-sonnet-5-5-medium` is `sonnet medium`, and `gemini-4-neon-xhigh` is `inherit-parent`.
- Write. Write `.claude/rules/pstack-models.md` with no frontmatter, then the comment lines, the `# budget` line, and one line per role from step 5. Overwrite the whole file. Never put the role lines in `CLAUDE.md` or `AGENTS.md`.

## Paths

| Cursor | Claude Code |
| --- | --- |
| `.cursor/skills/`, `~/.cursor/skills/` | `.claude/skills/`, `~/.claude/skills/` |
| `~/.cursor/plugins/`, `.cursor-plugin/plugin.json` | `~/.claude/plugins/`, `.claude-plugin/plugin.json` |
| `.cursor/rules/*.mdc`, always-applied rules | `CLAUDE.md`, or `AGENTS.md` when no `CLAUDE.md` exists. Claude Code never reads `.mdc` files. The model rule is the exception. See Models. |
| `https://github.com/cursor/plugins/blob/main/pstack/<path>` | `<pstack>/<path>` when that file exists. The plugin ships the skills, `docs/guide/`, and `README.md`. Read the local copy and never fetch it. Give the user the URL when they need a link. |
| Transcripts in `~/.cursor/projects/<slug>/agent-transcripts/` | `~/.claude/projects/<slug>/<session>.jsonl`. The slug is the workspace path with each `/` and `.` changed to `-`, so `/Users/you/proj` is `-Users-you-proj`. The newest `.jsonl` directly in that folder is the current session. Its `<session>/subagents/` folder holds subagent transcripts. Read only this workspace's folder. |

## Cursor-only features

Claude Code has no Cursor Automations, Bugbot, Cursor cloud agents, or built-in PR tool. When a step needs one, put one line in your reply, `Skipped in Claude Code: <step>. <reason>.`, then go on to the next step. Do not stop, ask, or retry. When a later step needs what the skipped step made, such as a URL or a key, leave a placeholder and name it in the line.

| Cursor | Claude Code |
| --- | --- |
| Cursor Automations: routines, `update_state` routine calls, `api2.cursor.sh/automations` webhooks, routine wakes, and `SendToUser` secret requests | Skip with the line. |
| Bugbot | Bugbot comments on a GitHub PR are ordinary review threads, so triage them with the forge command that the step gives. Skip a step that starts, waits for, or configures Bugbot when the PR has no Bugbot check or comment. |
| Cursor cloud agents | `environment: "cloud"` maps to a worktree, as in Subagent fields. Skip a step that needs the cloud agent itself, such as its dashboard status or its own machine. |
| A built-in PR tool | Use the forge command that the step gives, such as `gh-axi pr create`. That is not a skip, so write no line. |

## Local changes for this install

These rules override anything above and anything in a skill.

- GitHub: use `gh-axi` wherever a step says `gh`. The one exception is `skills/poteto-mode/scripts/watch-pr`, which parses raw `gh` JSON and still calls `gh`.
- Browser and web UI automation: use `chrome-devtools-axi` (`open`, `snapshot`, `click @<uid>`, `fill @<uid> <text>`, `screenshot`) in place of `control-ui`, Playwright, or the default browser tools.
- Cloud sessions: `.claude/hooks/axi-session-start.sh` installs `gh-axi` and `chrome-devtools-axi` at session start. If either is still missing or fails, use `gh` or `git` and the session's own tools instead, and say so in one line. Expect `gh-axi` failures there: the cloud proxy rejects `gh` subcommands that use GraphQL, such as `gh pr` and `gh issue`. The cloud image ships Chrome for Testing (`CHROME_PATH` is set) for `chrome-devtools-axi`.
- Pushing: use plain `git push` to `origin`. pstack runs do not use `gnhf` or `no-mistakes`.
- Models: Fable is not available, so use Opus 5.5 wherever a skill names Fable. Decision-making agents (judgment, prose, review and design panels, arena judges) run on `opus`. Coding agents (feature, refactoring, bug-fix, perf-issue, hillclimb, swarm workers, `poteto-agent`) run on `sonnet` with `effort: "medium"`.
