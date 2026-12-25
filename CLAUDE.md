# Robust manipulation stack

What this project is and where it stands: `README.md`. The design vocabulary and the target spec: `docs/reframe.md`.

These rules are a copy of the owner's global agent rules, so that cloud sessions follow them too.

## Agent toolkit rules

### GitHub: `gh-axi`
- Use `gh-axi` instead of plain `gh` for all GitHub work: repos, PRs, issues, releases, workflows, API calls.
- Run `gh-axi --help` (or `gh-axi <command> --help`) for usage. `gh-axi` with no arguments shows a dashboard.
- In cloud sessions a SessionStart hook installs it (`.claude/hooks/axi-session-start.sh`). If it is missing or a command fails, use the session's own GitHub tools or `gh api` instead and say so. The cloud proxy rejects `gh` subcommands that use GraphQL, such as `gh pr` and `gh issue`.

### Browser automation: `chrome-devtools-axi`
- Use `chrome-devtools-axi` for browser automation: opening pages, snapshots, screenshots, clicking, filling forms, console and network inspection, Lighthouse and performance traces.
- Typical flow: `chrome-devtools-axi open <url>`, then `snapshot`, then `click @<uid>` / `fill @<uid> <text>`.
- The same hook installs it in cloud sessions, where the image ships Chrome for Testing (`CHROME_PATH` is set). If it fails, say so and go on without it.

### Continuous / long-running work: `gnhf`
- Use `gnhf` for continuous, iterative or long-running agent work (for example, overnight tasks). It is installed on the owner's machine only, not in cloud sessions.
- Example: `gnhf --agent claude --max-run-time 2h --worktree "<objective>"`.
- Always set a bound: `--max-iterations`, `--max-tokens`, `--max-run-time` or `--stop-when`.

### Writing code: readability first
- Readable code comes before everything else: before cleverness, brevity and micro-optimization.
- Follow the established best practices and conventions of the language, framework and project.
- Write relatable code that a new teammate can follow on first read: clear names, small focused functions, plain control flow, and comments that explain why rather than what.

### Pull request descriptions
- Describe what changed and why, in plain language.
- Do not include an "Intent" section.
- Do not include a "Generated with Claude Code" line or any other note that an AI or LLM wrote the change or the description.
- Do not use emoji.
- Use few or no adverbs.
- Do not use dashes as punctuation. Prefer short paragraphs to long dash bullet lists.
- Do not end with a pipeline or validation report section.

## Model team: Sonnet builds, Opus advises and checks, Haiku searches

Where the session offers the advisor tool, consult the advisor before you commit to an approach, when the same error comes back twice, and before you say a task is done. Run the checker (`.claude/agents/checker.md`) before you call any task done. Send search and docs lookup to Explore (`.claude/agents/Explore.md`). If a subagent must write code, give it model sonnet, never haiku. For a small task that fits in this session, skip subagents and do it yourself.

## pstack

pstack (from [cursor/plugins](https://github.com/cursor/plugins/tree/main/pstack), MIT, with the owner's local changes) is copied into `.claude/` so cloud sessions have it:

- skills in `.claude/skills/`, agents in `.claude/agents/`, guide and adapter in `.claude/docs/`
- per-role model choices in `.claude/rules/pstack-models.md`

Before you follow a pstack skill, read `.claude/docs/harness/claude-code.md`. Commands have no `pstack:` prefix here, so `/pstack:reframe` is `/reframe`. `.claude/settings.json` turns off the locally installed pstack plugin in this repository, so local and cloud sessions both use this copy. Where pstack's own README, guide or `/poteto-help` mention the `pstack:` prefix or `~/.claude/rules`, this section and the adapter win.
