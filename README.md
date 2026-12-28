# Robust manipulation stack

A manipulation software stack with three parts: a probabilistic occupancy map, a PRM motion planner with stratified (cell-based) sampling, and grasp synthesis from the principal axes of the object's point cloud. It is meant to work under environmental uncertainty.

The first version runs end to end in simulation. A Franka Panda in MuJoCo looks at a cluttered table through one noisy depth camera, builds the map, picks a grasp on the target, plans around what it cannot see and lifts the target away. The design decisions behind it are in `docs/decisions.md`.

## Code

The package is `src/robust_manipulation`:

- `sim/` builds the scene (Panda from MuJoCo Menagerie, YCB objects on a table), renders noisy depth, executes joint paths with friction grasps and answers ground-truth collision queries.
- `mapping/` is the OctoMap occupancy map (D1), the collision grids that apply D2's rules for unknown space, registration of extra cameras to the first, and an optional correction of each camera's pose against the table and the robot's own body.
- `grasping/` segments the target, builds grasp candidates from the principal axes of its points, scores them and keeps the reachable ones. It can first complete the unseen side of the target by mirror symmetry (off by default).
- `planning/` is the robot's sphere model, the grid collision checker, the samplers (D3), the lazy PRM, and the joint waypoints that carry the hand along a straight line.
- `guarded_approach.py` brings the hand down a straight line and shifts it when a finger touches something early; `regrasp.py` optionally detects a failed grasp from the finger opening and tries again.
- `pipeline.py` runs one trial from sensing to lifting. `evaluation/` runs many trials and reports success with confidence intervals, collisions, and D1's false-free and false-blocked counts.

### Setup

Python 3.13. Headless rendering needs EGL (on Debian or Ubuntu, `libegl1` and `libgl1-mesa-dri`).

```bash
python3.13 -m venv .venv
```

```bash
.venv/bin/pip install -e ".[dev,assets]"
```

```bash
.venv/bin/python scripts/fetch_assets.py --decompose
```

Assets go to `~/.cache/robust_manipulation`, or to `RMS_ASSET_DIR` when it is set.

### Tests and evaluation

```bash
.venv/bin/python -m pytest -q
```

GitHub Actions runs the suite on pushes to `main` and `claude/**` branches and on pull requests into `main`. It caches the fetched assets under a key built from `scripts/fetch_assets.py`, `src/robust_manipulation/assets.py` and `pyproject.toml`, so a change to any of them fetches again. GitHub keeps caches per branch: a new branch or pull request reuses the one `main` saved under the same key, and fetches again when `main` has none.

```bash
.venv/bin/python -m robust_manipulation.evaluation.run --trials 20 --workers 3
.venv/bin/python -m robust_manipulation.evaluation.run --trials 20 --workers 3 --variants decided decided-realistic
```

The first runs the original defaults, which every recorded result replays. The second runs the decided stack, `config.decided_stack()`: the configuration `docs/decisions.md` settles on, in a perfect cell and with realistic imperfections ("The decided stack"). Code that builds a stack for a cell should start from `decided_stack()`. On 240 held-out scenes with realistic imperfections it succeeds in 168 against the original defaults' 137, with no collisions. That run held 35 N per finger. On eight objects it was not developed on, that force lost light, round objects and the stack did worse than the defaults, 40 against 48 of 120; a study of three forces on both object sets then lowered it to 15 N, which got 60 of those 120 with no collisions. Those objects had served the diagnosis, so a final run on eight objects kept aside for it is the test.

The evaluation writes one JSON line per trial under `results/` and prints a summary per variant and scene type. `--variants` compares D2's unknown policy and its fingers-only loosening, D1's occupancy thresholds, D3's samplers, a second camera, camera self-calibration and a version of it weighted by the expected calibration error, the robot filter from the joint state (alone and with the weighted self-calibration), finding the target from geometry instead of labels (with the table's plane believed or fitted), a stack in which no step reads the labels, with and without the held grip force, regrasping, a held grip force of 35 N per finger in place of the hand's spring (and the decided stack with the spring, 15 N and 35 N), the grasp module's baselines and shape completion of the target by mirror symmetry, and repeats the default, both self-calibrations, the joint-state filter and geometric segmentation with realistic imperfections of the cell (encoder offsets, a robot model a little off, an offset table, depth bias), the default and the decided stack also at two and three times those sizes, and in a simulator whose grips do not creep, and the decided stack with an approach that gives up a grasp it would have to force; `--help` lists them. `--first-seed N` starts at seed N instead of 0, which is how the held-out runs used seeds the earlier runs did not. `--object-set held-out` draws the targets from eight more YCB objects (`assets.HELD_OUT_YCB_OBJECTS`), added to measure the stack on objects it was not developed on; their first run then served a diagnosis (`docs/decisions.md`, "Objects the stack was not developed on"). `--object-set confirmation` draws them from eight more (`assets.CONFIRMATION_YCB_OBJECTS`), kept for one final run; a smoke test of 9 trials touched them before it. `--resume` finishes a run that was cut off: it skips the trials the output file already holds, and stops if one of them was recorded under another configuration or before records carried one.

```bash
.venv/bin/python -m robust_manipulation.evaluation.sampler_study --seeds 50 --workers 2
```

The sampler study applies D3's decision rule: every sampler plans the same queries on the same maps, and the report says whether any of them replaces uniform.

```bash
.venv/bin/python -m robust_manipulation.evaluation.compare results/eval.jsonl --baseline default --variant self-calibrated
```

The comparison pairs two variants' trials by scene type and seed and reports the seeds gained and lost, the collisions and an exact McNemar p-value. It takes one or more result files, and `--json` prints the same report for scripts.

Results so far are in `docs/decisions.md`, from "First evaluation" on. Its "Waiting on the owner" list near the top collects the choices the measurements leave open and those the agent has taken.

## Files

- `docs/reframe.md` covers three things. It lists the readings the one-line description could have and which one was chosen. It ranks 11 terms by how much each changes what gets built, each with a confirmed citation. It also covers three neighboring fields, gaps the description leaves open, and two rewrites of the description: one you can say today and one target spec.
- `docs/decisions.md` settles open questions 1 and 3 and proposes answers to 2 and 4, records what the first integration changed, and reports every evaluation since. The planner uses a thresholded three-state map, and a risk-aware version gets built only if measurements call for it. Unknown space is treated as occupied, with rules for the robot's own body, the space outside the camera's view and the grasp.
- `docs/sources.md` lists every source cited in the reframe, with the URL that loaded and the exact quote that confirms the term's meaning. It ends with the sources that were cut because they could not be confirmed.
- `CLAUDE.md` and `.claude/` carry the agent setup into cloud sessions. That covers the agent rules, the [pstack](https://github.com/cursor/plugins/tree/main/pstack) skills and agents (MIT, see `.claude/LICENSE`), the checker and Explore agents, and the pstack model choices. A SessionStart hook installs `gh-axi` and `chrome-devtools-axi` in cloud sessions. Not carried over: the default and advisor model settings, other personal skills, the BuildPartner plugin, and `gnhf`.

## Open questions

1. Does the planner use the map's occupancy probabilities (a chance-constrained PRM), or a thresholded map? Settled in `docs/decisions.md` (D1).
2. Does "stratified" mean the sampler (cell-based sampling) or contact modes (a stratified configuration space)? Proposed answer in `docs/decisions.md` (D3).
3. Should unknown space be treated as free or as occupied? Settled in `docs/decisions.md` (D2).
4. Which robot, which simulator, and which object set should evaluation use (for example YCB)? Proposed answer in `docs/decisions.md` (D4).
