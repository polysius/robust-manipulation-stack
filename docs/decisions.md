# Decisions

Answers to open questions 1 and 3 from the README. Both decide how the occupancy map talks to the PRM planner, which has to be settled before either module is written.

Status: proposed on 2026-12-25. The owner accepts or overrides each one.

Term numbers below refer to the ranked list in `docs/reframe.md`. Both decisions assume a fixed camera that sees the scene from one pose, as in a tabletop cell. A wrist camera that re-senses during the motion would reopen D2.

## D1. The planner uses a thresholded three-state map. A risk-aware version waits for evidence

Answers open question 1: does the planner use the map's occupancy probabilities, or a thresholded map?

### Decision

The map never thresholds. It hands the planner each voxel's occupancy probability and an unknown flag, as term 2 asks. The planner decides what to do with them, so the choice below can change without touching the map.

**v1, thresholded (build this).** Each voxel is in one of three states. It is occupied if its probability is at least 0.5 (log-odds at least 0, the test OctoMap's `isNodeOccupied` uses), unknown if no sensor ray has reached it, and free otherwise. Occupied voxels block, and unknown voxels follow D2. Every link's collision geometry gets a fixed padding of one or two voxels, so the arm keeps a margin from everything the map marks as occupied. Collision checking is lazy (term 10): after each map update, the planner rechecks only the edges on the path it is about to use.

v1 is the baseline for how the map feeds the planner. The sampler and grasp baselines named in the reframe (uniform PRM, centroid grasp) are separate.

**v2, risk-aware edges (build only if v1's data asks for it).** Build v2 only if v1's collisions in simulation cluster in voxels with thin evidence, such as space seen free once or twice. Two forms are worth trying. In the simple one, each swept voxel adds its log-odds above the clamping floor, so well-observed free space costs nothing. In the stronger one, each log-odds level is mapped to a probability fitted against ground-truth occupancy in simulation, which makes it a calibrated number. Either way:

- Search on per-edge scores, and keep the search lazy: edge length is a valid lower bound on the weighted cost, and edge scores are cached per map revision.
- Before a path is reported or compared with another, rescore it over the union of voxels the whole path sweeps. Per-edge sums count the arm's volume at every roadmap node twice, so the same route would score worse on a denser roadmap.
- Call it risk-aware, not chance-constrained. Even calibrated per-voxel numbers only combine into a path probability under the independence assumption, and a weighted sum of length and risk finds only the paths on the convex part of the length-versus-risk curve, so it cannot promise the best path under a given risk bound.

### Why not go straight to chance constraints (reading B)

OctoMap's values count evidence. They are not calibrated collision probabilities. Clamping exists so the map can still change, and it sets a floor. With OctoMap's defaults, a voxel seen free five times reaches the clamping minimum of 0.1192, and more misses keep it there. Under term 1's formula (one minus the product of the swept voxels' free probabilities), that floor alone makes well-observed free space look dangerous:

| Free space swept | Voxel size | Voxels | Edge risk |
|---|---|---|---|
| 10 cm cube | 5 cm | 8 | 0.64 |
| 10 cm cube | 2 cm | 125 | 1.00 |
| 10 cm cube | 1 cm | 1000 | 1.00 |

Every edge an arm link sweeps would score close to certain collision. Treating floor voxels as risk zero does not fix it. It moves the problem to voxels seen free only one to four times, which sit at 0.40, 0.31, 0.23 and 0.165: eight voxels at 0.165 already give risk 0.76. Unknown voxels at the 0.5 prior are worse still. A real probability needs the calibration step described under v2, and that can only be fitted once v1 runs in simulation.

### Why not commit to v2 now

In a static scene, five observations drive a voxel to a clamp. A noise-free simulated camera that integrates five or more frames produces a map that is free at the floor and occupied at the cap, with almost nothing in between. On such a map v2 behaves like v1, and the comparison shows nothing. Whether the map holds enough in-between voxels to matter is a number to measure, not to assume.

With a threshold, the unknown-space policy in D2 is the planner's main defense against what it cannot see, so D2 carries most of the robustness.

### Failure modes of v1, and their bounds

- **Thin evidence reads as free.** A voxel with one hit and three misses has log-odds -0.37 and counts as free, so a thin object seen only a few times can vanish. Padding helps only when part of the object reads occupied. The threshold sweep below measures how often this happens.
- **Ghosts.** A voxel at the occupied cap needs nine misses to read free again. After a pick, the object's old location stays occupied for nine scans. Clear that region when the object is attached to the gripper, and re-sense before each execution.

### What to measure

In simulation, check every executed path against ground-truth geometry:

- false-free plans (the arm collides) and false-blocked plans (no path found when a ground-truth-free path exists)
- both of those with the occupancy threshold set to 0.3, 0.5 and 0.7
- the share of observed voxels sitting at a clamp after a fixed number of frames

Use a fixed frame count and a depth-noise model in the simulated camera. Without noise the map is all-or-nothing and the threshold sweep and any v2 comparison are empty. If success barely moves with the threshold, the probabilities carried nothing the planner needed.

## D2. Unknown space is occupied, with rules for the robot, the cell and the grasp

Answers open question 3: should unknown space be treated as free or as occupied?

### Decision

Unknown voxels block. Two rules decide what counts as unknown or blocked in the first place, and one exception lets the grasp happen.

**Robot filter.** Remove the robot's own points from each depth image before it goes into the map, using the joint state at the moment the image was taken. Sense from a pose where the arm is out of the camera's view when the task allows it, so the arm does not shadow the table. The start state of every query is valid by definition, and the robot's padded body at that state counts as free.

**Static cell model.** The map covers a workspace box around the robot's reach. A static model of the cell (table, walls, mounting) is always occupied, and it wins over every exception below. Space outside the camera's view, such as the volume near the base and above the frustum, is free unless the cell model says otherwise. This rests on one assumption the evaluation has to respect: the camera sees the whole table, and clutter only sits on the table.

**Grasp exception.** A single depth view sees only the camera-facing side of the target, so a side grasp puts one finger in the target's own occlusion shadow. For the finger links only, unknown voxels in that shadow count as free: the voxels along camera rays behind the target's points, up to the gripper's maximum opening along each ray. Nothing else is freed. The hidden backs of neighboring objects and the table behind the target still block. The exception holds through approach and closing, and the fingers may touch the target's own voxels while they close. Once the fingers close, the target is attached to the gripper as a collision object. Until the next scan updates them, the target's old voxels and its shadow are ignored in checks against the fingers and the attached target, so retreat and lift do not start in collision.

**When unknown space blocks every path or grasp**, the answer is another view, not switching unknown to free. Until a second view exists, log the attempt as a failure caused by unknown space.

The policy, both rules and the exception are configuration switches (`unknown: occupied | free`, plus one on/off flag each for the robot filter, the cell model and the grasp exception), so evaluation can ablate them. Nav2 exposes its unknown-space handling as named parameters in the same way, such as `inflate_unknown` (reframe, neighboring fields).

### Why not free

On a tabletop, unknown space is mostly the occlusion shadow behind objects, which is where hidden clutter sits. A 20 cm object seen by a camera 0.8 m above the table and 0.9 m away horizontally casts a 0.30 m shadow (`L = h·D / (H - h)`). Treating that space as free lets the planner route the arm through what the camera never saw. A collision there is the failure this stack exists to prevent.

Unknown-as-free is also the default a standard pipeline gets without deciding. OctoMap stores unknown space as missing nodes. FCL's octree collision check descends only into nodes that exist. With cost tracking on, it also visits missing nodes, but only to record a cost, never to report a collision. Unknown voxels never collide unless the stack adds them on purpose.

### Why not occupied with no rules

Each rule above prevents a failure that would look like a planner or grasp bug instead of a map policy. Without the robot filter, the start state can sit in the arm's own shadow and every query fails at its first node. Without the cell model, the camera's blind spots block the elbow and shoulder. Without the grasp exception, side grasps never pass the collision check, and grasps get narrowed to top-down ones without anyone deciding that. Without attaching the target, retreat fails.

### What to measure

- Success rate and ground-truth collisions for unknown as free, unknown as occupied, and unknown as occupied with the rules.
- How often unknown space alone causes "no path" or "no grasp", and how often each rule and the exception are used.
- Contact with anything other than the target, and contact with the target before the fingers close.

The randomized scenes must hide obstacles behind taller objects on purpose. Without such scenes, unknown-as-free looks as good as the others and the comparison means nothing.

## How these were checked

Two reviewers answered both questions from the reframe alone, without seeing this draft. Both reached the same decisions: a thresholded map first, and unknown space treated as occupied with exceptions. Both also found the clamping-floor problem on their own. A third reviewer argued for every rejected option, and a fourth checked the math, the quotes and the consistency with the reframe. Their corrections are folded in above. v2 became conditional, and its path scores moved from per-edge sums to the union of swept voxels. The robot filter and the cell model were added. The grasp exception was narrowed to the target's own shadow and extended through retreat. Several overstated claims about search and calibration were cut.

## Still open

Questions 2 (what "stratified" means) and 4 (robot, simulator, object set) stay open. The reframe's target spec already brackets unknown space as occupied, which D2 confirms. Language, framework and simulator are not decided yet.

## Sources

OctoMap defaults | https://raw.githubusercontent.com/OctoMap/octomap/devel/octomap/src/AbstractOccupancyOcTree.cpp
- "setOccupancyThres(0.5);   // = 0.0 in logodds"
- "setProbHit(0.7);          // = 0.85 in logodds"
- "setProbMiss(0.4);         // = -0.4 in logodds"
- "setClampingThresMin(0.1192); // = -2 in log odds"
- "setClampingThresMax(0.971); // = 3.5 in log odds"

FCL octree collision, function `OcTreeShapeIntersectRecurse` | https://raw.githubusercontent.com/flexible-collision-library/fcl/master/include/fcl/narrowphase/detail/traversal/octree/octree_solver-inl.h
- "if(tree1->nodeChildExists(root1, i))"
- "else if(!s.isFree() && crequest->enable_cost)"
- The branch for a missing node starts with "if(!root1)", calls `cresult->addCostSource` and ends with "return false;", so a missing node never reports a collision.

OctoMap's own statement that "Unknown areas of the environment are implicitly encoded in the map" is in `docs/sources.md`.

The numbers follow from these values. A miss adds -0.405 in log-odds, so five misses reach the floor of -2, and an edge's risk is `1 - (1 - 0.1192)^n` for `n` voxels at the floor. A voxel at the cap of 3.5 needs nine misses to fall below 0. One hit and three misses give 0.847 - 3 × 0.405 = -0.37.
