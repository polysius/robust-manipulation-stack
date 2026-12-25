# Robust manipulation stack

A manipulation software stack with three parts: a probabilistic occupancy map, a PRM motion planner with stratified (cell-based) sampling, and grasp synthesis from the principal axes of the object's point cloud. It is meant to work under environmental uncertainty.

There is no code yet. This repository holds the design vocabulary worked out before building, and the first design decisions.

## Files

- `docs/reframe.md` covers three things. It lists the readings the one-line description could have and which one was chosen. It ranks 11 terms by how much each changes what gets built, each with a confirmed citation. It also covers three neighboring fields, gaps the description leaves open, and two rewrites of the description: one you can say today and one target spec.
- `docs/decisions.md` settles open questions 1 and 3 and proposes answers to 2 and 4. The planner uses a thresholded three-state map, and a risk-aware version gets built only if measurements call for it. Unknown space is treated as occupied, with rules for the robot's own body, the space outside the camera's view and the grasp.
- `docs/sources.md` lists every source cited in the reframe, with the URL that loaded and the exact quote that confirms the term's meaning. It ends with the sources that were cut because they could not be confirmed.
- `CLAUDE.md` and `.claude/` carry the agent setup into cloud sessions. That covers the agent rules, the [pstack](https://github.com/cursor/plugins/tree/main/pstack) skills and agents (MIT, see `.claude/LICENSE`), the checker and Explore agents, and the pstack model choices. A SessionStart hook installs `gh-axi` and `chrome-devtools-axi` in cloud sessions. Not carried over: the default and advisor model settings, other personal skills, the BuildPartner plugin, and `gnhf`.

## Open questions

1. Does the planner use the map's occupancy probabilities (a chance-constrained PRM), or a thresholded map? Settled in `docs/decisions.md` (D1).
2. Does "stratified" mean the sampler (cell-based sampling) or contact modes (a stratified configuration space)? Proposed answer in `docs/decisions.md` (D3).
3. Should unknown space be treated as free or as occupied? Settled in `docs/decisions.md` (D2).
4. Which robot, which simulator, and which object set should evaluation use (for example YCB)? Proposed answer in `docs/decisions.md` (D4).
