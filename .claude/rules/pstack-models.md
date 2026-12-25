# pstack model configuration. One line per role. Delete a line to fall back to the skill default.
# `inherit-parent` or `auto` as a value: the role runs on the parent chat model (omit Task `model` and spawn `generalPurpose`).
# Rule of thumb: decision-making roles run on Opus 5.5, coding roles run on Sonnet 5.5 medium. Fable is not available.
# defaults: 3
# budget: large (xhigh)
feature, refactoring: sonnet medium
bug-fix: sonnet medium
perf-issue: sonnet medium
hillclimb: sonnet medium
judgment and prose: opus xhigh
arena runners: opus high, opus high, inherit-parent
arena cross-judge pool: opus high, inherit-parent
swarm workers: sonnet medium
interrogate reviewers: opus high, opus high, inherit-parent
