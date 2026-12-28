# Decisions

Answers to the four open questions from the README. D1 and D2 decide how the occupancy map talks to the PRM planner. D3 decides what the planner's sampler is, and D4 what the evaluation runs on.

Status: D1 and D2 accepted by the owner on 2026-12-25. D3 and D4 proposed on 2026-12-25; the first implementation follows them, and the owner can still override either. The first integration added one sentence to D2's cell model, which awaits the owner's review; it and the other integration changes are listed in "What the first integration changed". The sampler study changed when D3's end-biased samples are drawn, which also awaits review. On 2026-12-26 the owner gave the agent the open decisions; those it took are marked **Decided** below, each with how to undo it ("The decided stack"). One of them amends D2: the finger links may enter unknown space. One, the grip force, was reopened when objects the stack had not seen contradicted it, and settled again by a study of three forces.

### Waiting on the owner

What the evaluations settled, and what they leave for the owner to decide. Each item names the section with the evidence.

- **Confirm or revert:** D2's cell model now frees unknown space outside the table's column ("What the first integration changed").
- **Confirm or revert:** D3's end-biased samples are drawn only when the roadmap has no route without them ("D3's sampler study").
- **Decided:** the fingers may enter any unknown space during approach, closing and lift. That amends D2's "nothing else is freed" for the finger links only; the hand, the rest of the arm, transit and the planned pre-grasp keep D2's rules. Over 100 beside scenes it gained 8 and lost none against D2, with no collision, while treating all unknown space as free got 75 against 49 with 11 collisions ("Fingers in unknown space, end to end"). Inside the decided stack on the development seeds it gained 8 and lost 1 (96 against 89 of 120, p 0.04), 6 of the gains in beside scenes, with no collision ("The decided stack"). To undo it, remove the `map` line from `decided_stack`.
- **Decide:** whether a second fixed camera belongs in the cell (D4). With D2 unchanged and the extra camera registered to the first, it raised beside-scene success from 42% to 56% with no collisions, and hidden scenes went 12 against 13 of 20 ("A second view"). Left to the owner because it means buying and mounting hardware; the agent recommends it if the cell can take one.
- **Decided:** the weighted self-calibration is part of the decided stack ("The decided stack"). In a perfect simulation the first fit cuts the pose error against the robot about tenfold and, over 230 scenes, half of them held out, gains 30 and loses 12 against the default (p below 0.01), with no collisions. With realistic imperfections its gain disappears, 77 against 78 of 120: a robot model 1 to 2 mm and 1 to 2% off per link leaves about 10 mm of error at the objects, against 13 mm with no correction. A fit weighted by the calibration error the cell expects cuts that to 1.7 mm, and with all four imperfections from 11.6 mm to 3.3 mm. Over 240 held-out scenes with them it succeeds in 161 against the default's 142 (33 gained, 14 lost, p 0.008) and the first fit's 149 (21 and 9, p 0.04), with no collisions; on one of its two sets alone the gain is 83 against 78 (p 0.41). The evidence favors the weighted fit over the first fit and over none. Before turning it on for a real cell, set its prior from the spread of that cell's calibration and check the robot model against the robot's own depth images ("Correcting each camera against the table and the robot").
- **Decided:** a held grip force of 15 N per finger, in place of the 35 N first chosen on the development objects ("Why the mustard bottle's grasps fail"). The study's rule keeps the force with the most successes over the development objects, seeds 200 to 239, and the held-out objects, seeds 700 to 739: 15 N succeeded in 97 and 60, the hand's spring in 90 and 64, and 35 N in 96 and 40, with no collision in any run ("Choices settled before the confirmation", which also says when the rule was written). What the runs show is that 35 N is too much for light, round objects: against it 15 N gains 20 on the held-out objects and loses none. Between 15 N and the spring there is no clear difference, 7 gained and 4 lost over both sets (p 0.55): 15 N keeps the mustard bottle, 17 of 23 against 11, and the spring holds a few more bananas. The held-out seeds had served the diagnosis, so the final confirmation is the test. Every decided result recorded before this choice, the held-out 168 against 137 included, was measured at 35 N. Each name the change touched has a twin ending in `-grip-force-35` that replays its records, apart from two early files in which `decided-realistic` names the stack before the fingers loosening ("Rerunning the paired comparisons"). It joined `decided_stack` in commit 681a4db; to undo it, set the grip force there back to 35.0.
- **Settled by the data, no action needed:** D1's risk-aware version is not called for, since the threshold barely changes outcomes ("D1's threshold sweep"); uniform stays D3's sampler ("D3's sampler study"); D2's rules are needed, since without them no trial finds a grasp.

Term numbers below refer to the ranked list in `docs/reframe.md`. D1 and D2 assume a fixed camera that sees the scene from one pose, as in a tabletop cell. A wrist camera that re-senses during the motion would reopen D2.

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

**Static cell model.** The map covers a workspace box around the robot's reach. A static model of the cell (table, walls, mounting) is always occupied, and it wins over every exception below. Space outside the camera's view, such as the volume near the base and above the frustum, is free unless the cell model says otherwise. This rests on one assumption the evaluation has to respect: the camera sees the whole table, and clutter only sits on the table. By the same assumption, unknown space outside the table's column (the volume above its footprint) is free, which covers the space the robot's base hides from the camera. That sentence was added during integration and awaits the owner's review (see "What the first integration changed").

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

## D3. "Stratified" means the sampler, in the arm's joint space

Answers open question 2: does "stratified" mean the sampler (cell-based sampling) or contact modes (a stratified configuration space)?

### Decision

"Stratified" names how the PRM draws samples, not a contact-mode planner. The planner is one PRM in the arm's joint space, with each joint scaled to [0, 1] by its limits, and a sampler that plugs in:

- **uniform**, the default and the baseline;
- **cell-based**, as Geraerts and Overmars describe it (term 8): one random sample in the whole space, then one sample per cell after halving every joint, then again after halving each cell, with the cells at each level visited in random order so any prefix of the samples stays spread out;
- **scrambled Halton**, with a new scramble seed per trial so a failure is not the same deterministic one every run.

Every sampler runs under the same policy: nodes are checked when drawn, edges lazily (term 10). Budgets count collision checks, not seconds, so results do not depend on machine load.

On top of any sampler, a fixed share of samples (start at a quarter) is drawn near each query's start and goal, Gaussian around those configurations, for the narrow passages that even coverage misses (term 9). For the approach query that is the pre-grasp end, for the transfer query the post-lift start. These samples are drawn again for every query, since the pre-grasp changes with every grasp fallback and the map with every scan. The share is reported as its own ablation. *Changed after the sampler study, for the owner to confirm:* they are now drawn only when the roadmap has no route without them (see "D3's sampler study").

Cells live in joint space, not in the workspace. Geraerts and Overmars split the 3D workspace because their free-flying bodies have their position in it. For an arm, a workspace cell is only reachable through inverse kinematics, and spreading the hand's position does not spread the roadmap.

### What the owner meant

The repository cannot settle it. "Stratified" sits next to "PRM", a planner defined by how it samples, and nothing in the description mentions contact, transit, transfer, regrasping or a mode search. But in manipulation, "stratified" on its own does name contact strata (term 11), and the README's "(cell-based)" came from the reframe's rewrite, not from the original sentence. The evidence leans toward the sampler. The next paragraph is why the answer would be the same either way.

### Why not contact modes (reading C)

D2 already gives pick-and-place its modes: approach (transit), closing under the grasp exception (contact) and retreat and lift with the target attached (transfer). Their order is fixed, and the grasp module and inverse kinematics pick the switch points (term 5), falling back to the next grasp when planning fails. So the planner answers two ordinary queries on one roadmap: start to pre-grasp, and post-lift to a fixed drop-off configuration above a clear part of the table (choosing placements is out of scope). The final approach, closing and lift are short scripted motions checked against the same map. The two queries see different collision setups under D2: the grasp exception during approach, and during transfer the attached object, modeled as the target's voxels plus its shadow up to the gripper's opening. So the lazy edge cache is keyed by map revision, setup and grasp, never by revision alone. A stratified configuration space pays off when the order of modes has to be searched, as in regrasping, choosing placements or pushing. Nothing in the project asks for that.

### What to expect from the sampler

Little. Two reviewers measured coverage with separate scripts, and a checker reran a reduced version. In 7 dimensions, at roadmap sizes from 1,000 to 20,000 samples, uniform, cell-based and Halton samples leave empty gaps within a few percent of each other. Near a complete level the cell-based sampler does better, about 5 to 10% below uniform at 10,000 to 16,513 samples, though the largest gap is a noisy estimate. In low dimensions the same idea pays off: the hierarchical sampler shrinks the gap by about 26% in 2D and 13% in 3D at complete levels, while a full jittered grid gives only 3% in 7D. The reason is how cells multiply: halving all 7 joints gives 2^7 = 128 cells, the next level 16,384 and the one after 2,097,152. A roadmap only completes the second level after 1 + 128 + 16,384 = 16,513 samples. Geraerts and Overmars observed that the cell-based approach "seemed to have the lowest variance" on one of their scenes, and run-to-run variance, not speed, is the effect to look for.

### Failure modes, and their bounds

- **Cells that lie mostly in collision take several draws.** The sampler draws up to 5 times per cell and logs each cell's free fraction, not a skip count: a cell that is 30% free still fails five draws 17% of the time, so a skip says little. Retrying also leans the samples toward cluttered cells, which mixes obstacle bias into the comparison. That is why every sampler runs under the same node-check policy and samplers are compared at equal numbers of valid nodes.
- **Joints are not equal.** Proximal joints sweep far more volume than the wrist. Scaling by joint limits is the baseline. A finer split on the first four joints is a variant to test, not a default.
- **Narrow passages near the grasp** are untouched by any even-coverage sampler. That is what the pre-grasp samples are for.
- Every cell at every level is eventually visited, so the cell-based sampler keeps the PRM's probabilistic completeness.

### What to measure

Three scene types: an open table, clutter with obstacles hidden behind taller objects (D2), and a narrow reach. For each sampler, with and without the pre-grasp samples, run 20 to 50 seeds and record:

- success within a fixed time budget
- time and collision checks to the first solution
- the seed-to-seed spread of solve time
- roadmap nodes at the time of solving
- success split by query (approach versus transfer)
- the empty-gap statistic of the collision-free samples, as a check on the samplers themselves

The decision rule is set now, before the data. For each scene type, run 50 seeds per sampler, which is enough to resolve a ratio of spreads near 2. Compare each sampler with uniform on collision checks to the first solution, using bootstrap 95% confidence intervals on the difference of medians and on the ratio of interquartile ranges, and Wilson intervals on success within the budget. A run that times out counts at the budget, and where more than half the runs of a sampler time out, compare success alone. Uniform stays the default unless another sampler shows an improvement whose interval excludes zero, in the median or in the spread, on at least two of the three scene types, without a worse success rate.

### Wording

Write it this way, and never "stratified PRM" or "stratified" alone:

> A probabilistic roadmap (PRM) planner in the arm's joint space with a pluggable sampler (uniform, cell-based stratified and Halton, benchmarked against each other), plus samples biased toward the pre-grasp region. Pick-and-place runs as fixed phases (approach, grasp, retreat with the object attached); the planner does not search over contact modes.

## D4. Franka Panda, MuJoCo and YCB, on the CPU

Answers open question 4: which robot, which simulator and which object set should evaluation use?

### Decision

- **Robot:** the Franka Panda with its own parallel-jaw hand, from MuJoCo Menagerie's `franka_emika_panda` model (Apache-2.0). It has 7 joints, all with limits, and the arm and hand come as one model with a working gripper actuator.
- **Simulator:** MuJoCo 4.2.0, pinned, running on the CPU. Depth images render headless through EGL (or OSMesa), which needs the system packages `libegl1` and `libgl1-mesa-dri` (or `libosmesa6`).
- **Objects:** YCB's `google_16k` meshes, fetched from the YCB bucket at setup and never committed. Concave objects such as the mug are split offline into convex parts with CoACD, once per object, and the parts are cached. Plain boxes and cylinders add extra hidden obstacles where a scene needs them.
- **Language:** Python 3.13 for everything first. The map uses OctoMap through `octomap-python`.
- **Own code for the PRM and the collision check.** OMPL would work: it ships Linux wheels, accepts custom samplers and leaves collision checking to user code. But the per-setup edge cache and the sampler comparison are the research part of this project, and a Python callback per check adds overhead to every OMPL query. OMPL's PRM and LazyPRM stay useful as a correctness baseline. FCL would need unknown voxels inserted as occupied to follow D2; the project instead checks spheres fitted to the Panda's links against a dense voxel grid with a distance field. Inverse kinematics is damped least squares on MuJoCo's Jacobian, with random restarts.

Development runs on Linux: cloud sessions, or WSL2 on the owner's Windows machine. MuJoCo, `octomap-python` and CoACD also publish Windows wheels, but headless rendering through EGL or OSMesa is Linux-only, so evaluation runs on Linux.

### What it covers

Two reviewers each built the same pieces from scratch in a cloud container with 4 CPUs and no GPU, and ran each piece. The pieces were not yet joined: in both runs the planner checked collisions against MuJoCo's ground truth, not the map, and the grasp was scripted at the object's known center of mass.

- A scene built in code (`MjSpec`): the Panda, a table, a fixed camera and YCB objects, with a cracker box placed to hide a mug from the camera.
- A 640x480 depth image in about 20 to 23 ms on the CPU, with a noise model added: axial noise growing with the square of depth, 1% dropped pixels and 2 mm quantization. The parameters come from a Kinect-style fit and are a starting point to tune.
- The segmentation image gives the object behind every pixel, which gives ground-truth labels for free.
- An OctoMap at 1 cm built from the noisy cloud, in which the hidden mug (no visible pixels) reads unknown. That is D2's case. The interiors of visible objects read unknown too, as expected, since no ray reaches them.
- Ground-truth collision checks from MuJoCo's own collision pass, at about 6,000 to 41,000 checks per second.
- A top-down grasp, held by friction, that lifted the soup can 0.15 to 0.28 m. Robot contacts with other objects were checked only at the grasp pose, before closing.

Measured pieces: map insertion took 0.3 to 1.9 s, an easy PRM query under 0.05 s, and the grasp's physics about 0.25 s. A full trial's time is not known until the pipeline is joined.

The evaluation adds what the red team asked for:

- **Depth renders from the collision geometry**, the same geometry ground truth uses, so false-free and false-blocked counts measure the stack, not mesh approximation.
- **A harder noise model**: mixed pixels at depth edges, which sit exactly at occlusion boundaries, and a camera pose error drawn once per trial (5 mm and 0.5 degrees to start). Independent per-pixel noise alone averages out over frames, and the map would clamp anyway.
- **A false-blocked oracle**: the same planner on ground-truth geometry with ten times the budget. A plan counts as false-blocked when the oracle finds a path and the stack does not.
- **Friction grasps.** The object is held by friction (elliptic cones, condim 4 or more, a raised impratio). A weld would make every lift succeed and hide grasp quality, so it is used only in planner-only runs.

### Runners-up

- **UR5e with a Robotiq 2F-85** (both in Menagerie): 6 joints, two models to join, and a four-bar gripper linkage that is harder to simulate. Choose it only if a lab UR is the hardware.
- **Drake 1.60** (BSD-3): better contact modeling and ships YCB models, but no Windows build and more setup per scene.
- **PyBullet**: the last release is 3.2.7 from January 2025, with no wheels past Python 3.11.
- **ManiSkill3** needs a Vulkan GPU to render, and **Isaac Sim** needs an NVIDIA RTX GPU and many gigabytes of downloads.
- **Google Scanned Objects**: more objects, but no physical set to buy. The reframe names YCB. It may serve later as a held-out object set.

### Known gaps

- **MuJoCo collides a mesh as its convex hull.** Until CoACD runs, the mug's handle opening is solid. Splitting the mug took about 90 to 100 s and gave 65 parts, so it is an offline step, cached once per object.
- **YCB mesh origins sit off-center**, about 8 cm on the soup can. Positions come from each geom's center of mass, not the body frame.
- **The robot filter in simulation is perfect by default.** It uses the segmentation image, while D2 defines the filter from the joint state. `CameraConfig.joint_state_filter` filters from the joint state instead ("The robot filter from the joint state"). After a grasp, the held object's pixels are removed along with the robot's, so the next scan does not map it as an obstacle.
- **The target's points, and the table points self-calibration fits, come from the segmentation image by default.** `SegmentationConfig.geometric` with `fit_table_plane` finds the target from geometry instead, and `CameraConfig.table_from_geometry` finds the table; both do as well ("Finding the target without labels").
- **Attaching the object in the planner's collision model (D2) is project code.** MuJoCo's own attach builds models; it does not attach at runtime.
- **MuJoCo 4.x is recent** (4.2.0 was published on 2026-12-16), so the version stays pinned.
- **Licenses.** MuJoCo and the Menagerie Panda are Apache-2.0, `octomap-python` and OMPL are BSD-3-Clause, CoACD is MIT. YCB is reported as CC BY 4.0, which needs attribution; that is not confirmed here, which is one more reason the meshes are fetched, not committed.

### If the hardware changes

With an NVIDIA GPU, MuJoCo's batched backends (MJX or MuJoCo Warp) run many randomized trials at once on the same models. With a physical robot, Franka now sells the FR3, which Menagerie also models, and the physical YCB kit matches the meshes.

## What the first integration changed

The first end-to-end runs failed in ways the decisions did not foresee. Each fix below is in the code; the first two touch D2 and are for the owner to confirm.

**The base's shadow is free (D2, cell model).** The camera faces the robot across the table, so the robot's base hides a wedge of space behind it. That space is in view but unknown, and D2 blocked it. Turning the first joint toward almost any target swings the shoulder into it. On the integration scene, 1.5% of uniform joint samples passed the collision check. Freeing unknown space outside the table's column, as the cell model's own assumption implies, raised that to 45%. Samples that leave the workspace box still count as blocked, so the box acts as a wall behind the robot.

**The arm starts parked above the camera's view (D2, robot filter).** Menagerie's home pose holds the hand over the table, and its shadow cut off every path down to the objects. D2 already asks to sense with the arm out of view; trials now start from an upright pose that leaves only the base and the two shoulder links in view.

**The camera driver filters flying pixels.** Mixed pixels at silhouettes put points behind objects, where no later ray can clear them. They blocked the far finger of top grasps and stretched a 5 cm brick past the gripper's 8 cm opening. The capture now drops pixels whose depth jumps more than 2 cm from a neighbor, as depth SDKs do, and the grasp cloud also passes a statistical outlier filter. The noise model is unchanged. The fingers' free region still covers every point labeled as the target, flying pixels included.

**Grasp depth follows the collision model.** The hand's spheres used to reach 2.2 cm behind the TCP against 3.7 cm for the real mesh, and D1 pads every sphere by 1 cm, so grasps as deep as the configured 4 cm palm never passed the check. The palm now has its own two rows of spheres, which reach 3.1 cm behind the TCP, and candidate depth is set from the model.

**The carried object stays above the table and clears its old place.** The target's shadow ran on below the table top, so the held object reached into the table and blocked the first configuration of every transfer. The held object is now cut at the table top and lifted 25 cm before transfer, more than the tallest object's 21 cm, so it also clears the unknown space around its old place.

**Map insertion traces every ray exactly, inside the workspace box.** Rays from pixels with no return were most of the 11.7 s a frame took to insert. Rays now end where they leave the box, which is all the dense grid reads, and an exact voxel traversal replaced sampling every half voxel. An intermediate speedup kept one ray per voxel at the ray's far end; rays that end in the same voxel can still pass on either side of a voxel nearer the camera, and the holes it left in open space blocked the arm, because unknown space blocks. A frame now takes about 0.8 s with no holes.

**The false-blocked oracle replays the whole grasp chain.** It first replanned only the path to the first grasp. In the cases it flagged, the stack had found that path and then dropped every grasp at the lift, so the flag compared different things. The oracle now runs the stack's chain (reachability, transit, approach, lift, transfer) for the same ranked candidates on ground truth with ten times the budget. It also runs when the map rejected every grasp pose, since D1's definition covers that case. Ground truth does not carry the object with the hand, so the oracle's transfer is more permissive than the stack's. Each grasp the stack drops records the step where it dropped.

**Scenes now test D2 directly.** Hidden objects were placed behind an occluder but the target was placed at random, so the hidden object was almost never near a finger or a link, and treating unknown space as free caused no collisions. Beside scenes stand the target next to the hidden object, across the camera's line of sight: their bounding circles are 2 to 4 cm apart, which leaves 2 to 6 cm between the objects themselves.

## First evaluation

`results/eval-third.jsonl`, at commit 298263b: D2's policy (`default`) against treating unknown space as free (`unknown-free`), 15 seeds of each scene type, with the false-blocked oracle on.

| Variant | Scenes | Success (95% interval) | Collisions | Outcomes |
|---|---|---|---|---|
| default | beside | 4 of 15 (11% to 52%) | 0 | grasp failed 8, no grasp 3 |
| default | hidden | 10 of 15 (42% to 85%) | 0 | grasp failed 4, no grasp 1 |
| default | open | 10 of 15 (42% to 85%) | 0 | grasp failed 3, no grasp 2 |
| unknown-free | beside | 7 of 15 (25% to 70%) | 2 | grasp failed 6 |
| unknown-free | hidden | 10 of 15 (42% to 85%) | 0 | grasp failed 4, no plan 1 |
| unknown-free | open | 10 of 15 (42% to 85%) | 0 | grasp failed 3, no grasp 2 |

Treating unknown space as free collided only in beside scenes, and both of its collisions were in the planned paths, so they count as false-free. D2 had no collisions in 45 trials. Its cost showed in the same scenes: in beside seeds 8, 9 and 13 the map ruled out every grasp pose, and treating unknown space as free succeeded in 8 and 13 and collided in 9. D2 expects a second view to recover these; the stack has one camera.

Fifteen seeds do not separate the two policies: the success intervals overlap, and 2 collisions in 15 trials has an interval of 4% to 38%. The direction matches D2's argument, but the round is too small to confirm it. False-blocked was not yet checked for trials where the map rejected every grasp, so the beside row's three are unscored. The oracle now covers them.

Across all scene types, the largest failure is the grasp itself: 28 of 90 trials planned and executed a grasp that slipped during the lift.

## Second evaluation

`results/eval-fourth.jsonl`: the same two policies after the grasp ranking change, 50 beside seeds and 20 each of open and hidden, with the oracle now also scoring trials where the map rejected every grasp. The beside trials ran at commit d085f87. The open and hidden trials started after the D1 and D2 measurements were merged (1be155b), so only they carry the new fields. Those measurements do not touch the trial's random draws, and replays of sample seeds gave the same outcomes at both commits.

| Variant | Scenes | Success (95% interval) | Collisions (95% interval) | No grasp or plan | False-blocked |
|---|---|---|---|---|---|
| default | beside | 21 of 50 (29% to 56%) | 0 (0% to 7%) | 16 | 16 of 16 |
| default | hidden | 13 of 20 (43% to 82%) | 0 | 1 | 0 of 1 |
| default | open | 15 of 20 (53% to 89%) | 0 | 2 | 2 of 2 |
| unknown-free | beside | 30 of 50 (46% to 72%) | 7 (7% to 26%) | 3 | 3 of 3 |
| unknown-free | hidden | 15 of 20 (53% to 89%) | 0 | 1 | 0 of 1 |
| unknown-free | open | 16 of 20 (58% to 92%) | 0 | 2 | 2 of 2 |

**D2 prevents collisions where they matter, and pays for it in success.** In beside scenes, treating unknown space as free collided in 7 of 50 trials, 6 of them already in the planned path, and D2 in none; the intervals do not overlap. Paired by seed, unknown-as-free succeeded where D2 did not in 14 scenes, 12 of them where D2 found no grasp, and D2 succeeded where unknown-as-free did not in 5, 3 of them collisions. In open and hidden scenes neither policy collided, and D2's lower success is within the noise.

**Why D2 finds no grasp beside a hidden object.** A replay of all 15 such scenes found no bug. The target stands partly in the occluder's shadow (55% to 82% of it visible), and in every scene each of the top 20 grasps puts the hand, the fingers or the pre-grasp pose into unknown space behind the occluder. That is D2 working as written: the hidden object sits in exactly that kind of space. Padding, the target's shadow region and the closing direction were each ruled out. The loosenings that would recover these scenes, measured as reachability against ground truth with the diagnosis's probe scripts (`results/beside-diagnosis/`, output in `probe3.out`):

| Loosening | Scenes with a reachable grasp | First grasp collides in ground truth |
|---|---|---|
| None (D2) | 0 of 15 | |
| The target's shadow runs 0.5 m instead of the gripper's opening | 1 of 15 | 0 of 1 |
| Fingers may enter any unknown space | 6 of 15 | 0 of 6 |
| Hand and fingers may enter any unknown space | 15 of 15 | 3 of 15 |
| All unknown space free | 15 of 15 | 2 of 15 |

Freeing unknown space for the fingers alone had no collisions here, but 6 scenes cannot show it is safe, and it breaks D2's "nothing else is freed". D2's own answer is a second view, measured in "A second view" below. Whether to loosen D2 is the owner's call.

**D1: after 5 frames the map is nearly binary.** Across the 80 open and hidden trials, 98.3% to 98.8% of observed voxels sit at the lower clamp and 0.9% to 1.2% at the upper clamp. With so few voxels in between, moving the threshold should change little; "D1's threshold sweep" below confirms it.

**Smaller findings.**
- The fingers needed D2's grasp exception at 58 of 74 executed grasp poses.
- The hand touched the target before closing in 24 of 74 executed trials. Those grasps failed 8 times in 24, against 7 in 50 without an early touch, so the approach's accuracy is the next thing to improve in grasping.
- The 2 open-scene trials without a grasp were not blocked by unknown space; the oracle found plans for both, so padding or noisy occupied voxels blocked them.

## A second view

D2 says another view should recover what one camera cannot see, so the evaluation has an optional `two-views` variant (commit 4c0d667, measured at db0a43c): a second fixed camera on a post at the robot's right, 1.1 m to the side, looking across the table. It has its own calibration error and frames, all frames go into one map, and the out-of-view rule frees only space neither camera can see. The default stays one camera (D4). `results/eval-twoview.jsonl`, against the second evaluation's one-camera runs on the same seeds:

| Scenes | One camera | Two cameras | Collisions |
|---|---|---|---|
| beside (50) | 21 (42%) | 31 (62%) | 0 and 0 |
| hidden (20) | 13 (65%) | 10 (50%) | 0 and 0 |
| open (20) | 15 (75%) | 17 (85%) | 0 and 0 |

**Beside a hidden object, the second view does what D2 expects.** 15 scenes gained a success (7 of them where one camera found no grasp) and 5 lost one. It beats treating unknown space as free, 62% against 60%, without that policy's 7 collisions.

**Elsewhere it is not free.** In hidden scenes 3 trials gained and 6 lost. Seeds 11 and 14 generated no grasp candidates at all, as did beside seed 11. The cause is calibration: each camera carries its own error, and in these scenes the two views of the target sit 1.7 to 2.8 cm apart. The merged target cloud then measures 7.7 to 11.4 cm across every closing direction, more than the gripper opens, while each view alone gives over 100 candidates, and so does the merged cloud with no calibration error. Registering each extra camera's cloud to the first, as multi-camera cells do, removes this.

**Registration.** Before its frames go into the map, each extra camera's cloud is now aligned to the primary camera's by point-to-plane ICP on the static scene (commit 649251d, `mapping/registration.py`). A correction that shifts the extra camera's cloud by more than 5 cm at its centroid, or turns it by more than 5°, is dropped. A turn moves the camera itself further, by its distance from the scene times the angle, up to about 11 cm for the side camera; on three beside seeds measured for this, the correction moved it 12 to 26 mm. That fixes the error between the cameras, not the error of both against the robot: after registration both carry the primary camera's error. On the same seeds, before the guarded approach existed (`results/twoview-registered/`):

| Scenes | Two cameras | Registered | Ideal registration | Collisions |
|---|---|---|---|---|
| hidden (20) | 10 | 12 | 12 | 0 |
| beside (50) | 31 | 28 | 28 | 0 |

The gap between the two cameras' views fell from a median of 27.5 mm to 2.4 mm on the beside seeds. Hidden seeds 11 and 14 and beside seed 11 get grasp candidates again and succeed. "Ideal registration" moves the second camera by exactly the primary camera's error, using ground truth; it gives the same totals, so what registration leaves is the shared error against the robot, not a registration fault. Beside falls from 31 to 28, but seed by seed 6 trials gained and 9 lost. Of the losses, 6 became failed grasps, 2 found no grasp and 1 no plan; of the gains, 4 had been failed grasps and 2 had found no grasp. Registration moves the map and the target's cloud by a few millimeters, and that flips trials both ways, through the grasps the map allows as well as through execution. The ideal run lands on 28 as well, so the 31 was not a level registration gave up. The unregistered runs predate the end-bias fallback (they ran at db0a43c); replaying the 15 seeds that changed with the fallback and without registration (7730aa7) reproduced every unregistered outcome, so registration, not the planner change, moved them. Registration adds 6 to 9 s per trial.

So with registration, a second camera gives beside 56% against one camera's 42% (21 of 50), and hidden 12 against 13 of 20, with no collisions. On success alone it no longer beats treating unknown space as free (56% against 60%), but it keeps a zero collision count against that policy's 7.

**The target's shadow with two cameras.** The first version freed, for the fingers, the space behind the target as seen from either camera. A voxel behind the target for one camera but in view of the other, and not behind the target from there, is hidden from that camera by something else, possibly the neighbor it belongs to. The shadow now keeps only what the target hides from every camera that could see it. That cost 3 beside successes (34 of 50 before, `results/twoview-union/`), with no collision in either version.

## D1's threshold sweep and D2 without its rules

`results/eval-fifth.jsonl`, at commit 1be155b, 20 seeds of each scene type, compared seed by seed with the default (threshold 0.5) runs of the second evaluation.

| Threshold | Open | Hidden | Beside (seeds 0 to 19) | Collisions |
|---|---|---|---|---|
| 0.3 | 14 of 20 | 12 of 20 | 7 of 20 | 0 |
| 0.5 (default) | 15 of 20 | 13 of 20 | 9 of 20 | 0 |
| 0.7 | 16 of 20 | 13 of 20 | 9 of 20 | 0 |

**The threshold barely matters.** 53 of the 60 seeds end the same way at all three thresholds, and none collides. That is D1's sign that the map's probabilities carry little the planner needs: with 98% of observed voxels at a clamp after 5 frames, few voxels change sides when the threshold moves. A lower threshold marks more noisy surface voxels occupied and loses a grasp or two beside hidden objects. The evidence D1 asked for does not call for the risk-aware version.

**Without D2's rules nothing works.** Treating unknown space as occupied with no robot filter, no cell model and no grasp exception ends every one of 60 trials without a reachable grasp, although the oracle finds a plan in 58. That is the case D2's rules exist for, now measured.

## D3's sampler study

`results/samplers-50.jsonl`, at commit d085f87, run by `python -m robust_manipulation.evaluation.sampler_study`. Each seed is sensed and mapped once. Every sampler, with the end-biased share at 0.25 and at 0.0, then builds its own roadmap from empty and answers the same two queries, start to pre-grasp and post-lift to drop-off, for the same grasp. A run's cost is the collision checks of the build and both queries to their first solution, with shortcutting off and a failed query counted at the budget. Only 55 of the first 100 narrow-reach seeds had a grasp to plan, so seeds 50 to 99 were added there.

| Scenes | Seeds | Uniform: median checks (IQR) | Cell against uniform: median difference, IQR ratio (95%) | Halton against uniform | Straight edge solved |
|---|---|---|---|---|---|
| open | 48 | 5,819 (124) | +2,192 to +2,377, 1.18 to 3.68 | -48 to +50, 0.60 to 1.99 | 89% |
| hidden | 46 | 5,824 (97) | +2,186 to +2,310, 1.06 to 3.97 | -41 to +35, 0.55 to 1.76 | 95% |
| narrow | 55 | 5,760 (90) | +2,118 to +2,272, 1.61 to 3.95 | -33 to +34, 0.51 to 1.23 | 98% |

Every query was solved, by every sampler.

**Uniform stays the default under the rule.** Cell-based sampling is worse in both the median and the spread on all three scene types. It needs about 2,200 more checks to place the same 2,000 valid nodes: about 29% of its draws pass, against 43% for uniform, because the retries in mostly blocked cells that "Failure modes" foresaw are spent in the blocked part. Halton is level with uniform. The empty-gap check behaves as predicted: at 2,000 nodes the cell-based sampler's largest gap is about 4% below uniform's and Halton's 1% to 3% below.

**The study says little about the planner.** The straight edge from start to goal solved 89% to 98% of queries, so the roadmap was rarely used; the narrow reach is tight for the hand but not for the arm, which comes down from above. For the same reason the end-biased samples showed only their cost: about 1,000 checks per run, 87% of the checks spent in queries, with no query they rescued. Their worth can only show where a detour is needed. A fourth scene, where a thin post stands in the way of the transfer swing, blocks the straight edge in 49 of 50 transfers; it came after the rule was set, so it is reported beside the three but cannot change the verdict.

**With detours, the samplers still tie** (`results/samplers-post.jsonl`, 50 seeds). The straight edge solved 49% of the post scene's queries, so the roadmap carried the other half. Every query was solved by every sampler. Against uniform's median of 7,447 checks, Halton's median difference is -996 to +372 and its spread ratio 0.42 to 1.29, and cell-based sampling is again worse (+2,044 to +3,647). The detours are short: uniform's queries alone take a median of 206 checks without end-biased samples.

**The end-biased samples cost and do not help, even there.** In the post scene they add about 1,000 to 1,300 checks per run and make the query checks' spread 1.7 to 10 times wider, and no query needed them. The data favors drawing them only when a query fails without them, which keeps them for the narrow passages D3 meant them for. The planner now does that (commit 312dcb9): it searches the roadmap with only start and goal added, and draws the end-biased samples and searches again only if no route exists, reusing every check from the first pass. On 25 post and 23 open seeds the fallback never ran and the cost per run fell to the share-0.0 figures (a median of 202 query checks in the post scene, against about 1,250 before). A synthetic test with a slot near the goal shows it still finds the narrow passage. This changes D3's text and awaits the owner's review.

## The grasp approach

The second evaluation found that the hand touched the target before closing in a third of executed trials, and those grasps failed twice as often. Replays of 11 such touches found all of them during the final approach, all an open fingertip on the object. With the camera's calibration error set to zero, 9 of the 11 disappeared: the object sat 6 to 31 mm from where the camera put it, against 6 mm of room per side beside a soup can. One came from the joint-space approach bowing 16 mm off the straight line, and one from a width the single view underestimated.

Two changes followed (commit 286d1ff):
- **The approach is a straight line.** The TCP follows IK waypoints 2 cm apart along the approach axis, and the planner checks that same path.
- **The approach is guarded.** The hand comes down slowly and stops when a finger feels more than 2 N. If one finger touched, the object reaches past it, so the hand backs out, shifts 1 cm toward that finger and comes down again, up to three times. A shift is taken only if the map finds the way out, the way down and the lift from the new grasp all free. After a shift, the lift rises from where the hand closed and then moves across to the planned lift, where the planned transfer starts. If both fingers touched, or the map or IK rules the shift out, the hand goes on slowly along the remaining waypoints of the line it was on; after the third shift it comes down slowly without stopping. In simulation the contact force stands in for what a real Panda would estimate from its joint torques, which has not been tried.

Held-out open and hidden seeds 300 to 329, without the oracle (`results/approach-heldout/`; "both changes" is `heldout_after2.jsonl`):

| | Before | Straight approach | Both changes | Both, no calibration error |
|---|---|---|---|---|
| Success (of 60) | 31 | 35 | 37 | 42 |
| Grasp failed | 18 | 13 | 11 | 6 |
| Early touches (executed trials) | 23 of 49 | 20 of 48 | 20 of 48 | 4 of 48 |
| Failures after an early touch | 12 | 8 | 5 | 3 |
| Collisions | 0 | 0 | 0 | 0 |

Six seeds gained a success and none lost one. The touches still happen about as often, but they now rarely end the grasp. The last column is a ceiling the stack cannot reach on its own: calibration error is now the largest single cause of failed grasps, and of the second view's lost scenes. Correcting each camera's pose against what the cell knows, such as the table plane and the robot's own body, would attack both.

## Third evaluation: the current stack

`results/eval-sixth.jsonl`: both policies at commit a5237d2, with the straight guarded approach, 50 beside seeds and 30 each of open and hidden, oracle on. It predates the fix that keeps the approach's fallback and lift on checked motions (67f5736); rerun with the fix on the same seeds and policy D2, without the oracle, no outcome changed in 110 trials, 11 of which corrected the approach (`results/approach-fix/`). Other jobs shared the machine, so its seconds per trial are not comparable with earlier runs.

| Variant | Scenes | Success (95% interval) | Collisions (95% interval) | No grasp or plan | False-blocked |
|---|---|---|---|---|---|
| default | beside | 20 of 50 (28% to 54%) | 0 (0% to 7%) | 16 | 16 of 16 |
| default | hidden | 21 of 30 (52% to 83%) | 0 | 3 | 2 of 3 |
| default | open | 24 of 30 (63% to 90%) | 0 | 2 | 2 of 2 |
| unknown-free | beside | 37 of 50 (60% to 84%) | 5 (4% to 21%) | 1 | 1 of 1 |
| unknown-free | hidden | 23 of 30 (59% to 88%) | 0 | 3 | 2 of 3 |
| unknown-free | open | 26 of 30 (70% to 95%) | 0 | 2 | 2 of 2 |

**The guarded approach helps the policy that reaches the object.** On the seeds the second evaluation shared, D2 went from 21 to 20 in beside scenes (one seed lost to a failed grasp), from 13 to 15 of 20 in hidden scenes and stayed at 15 of 20 in open ones. Treating unknown space as free went from 30 to 37 in beside scenes, gaining 7 seeds (4 had failed grasps, 2 had collided, 1 had found no plan) and losing none. D2 gives up 15 beside scenes before execution, the same 15 seeds as before, and no change to the approach can reach them; unknown-as-free executes in 49 of 50. The hand corrected its approach in 11 of D2's trials (10 succeeded) and 25 of unknown-as-free's (19 succeeded, 4 failed grasps, 2 collisions).

**So the beside gap widened.** Unknown-as-free now succeeds in 37 of 50 beside scenes against D2's 20, and still collides in 5, 4 of them already in the planned path; D2 in none. The collision intervals now touch (0% to 7% against 4% to 21%), where in the second evaluation they did not. Whether that is worth D2's 17 lost scenes is the owner's call, the same one as loosening D2 for the fingers ("Waiting on the owner"). The oracle found a plan in all 16 beside trials D2 rejected.

**What fails now.** With D2, 24 of 110 trials end in a failed grasp. The hand touched the target early in 21 of 89 executed trials, and 9 of those failed against 15 of the 68 without a touch, so early touches no longer explain most failed grasps. Calibration error against the robot remains the measured ceiling ("The grasp approach"). Three changes were then built and measured on these seeds: correcting each camera's pose against the table and the robot's body, regrasping after a failure the gripper detects, and baselines for the grasp module. Each has its own section below.

## Fingers in unknown space, end to end

The second evaluation measured the fingers-only loosening of D2 as reachability. It now runs end to end as the `fingers-in-unknown` variant (commit eec0840, off by default): during approach, closing and lift the fingers, and only the finger links, may enter any unknown voxel. The lift is included because it starts with the fingers where the approach left them. The guarded approach's corrections are checked on the same grid as the approach, so they get the loosening too, including the move across to a shifted pre-grasp. Transit, the planned pre-grasp and transfer keep D2's rules, and so do the hand and the rest of the arm. Same 110 seeds as the third evaluation, without the oracle, against D2 with the approach fix (`results/fingers-in-unknown/`, `results/approach-fix/`):

| Scenes | D2 | Fingers in unknown space | All unknown space free |
|---|---|---|---|
| beside (50) | 20 (28% to 54%) | 25 (37% to 63%) | 37 (60% to 84%) |
| hidden (30) | 21 | 21 | 23 |
| open (30) | 24 | 24 | 26 |
| Collisions | 0 | 0 | 5, all beside |

The free-space column comes from the third evaluation, before the approach fix, which changed no D2 outcome on these seeds.

**It closes 5 of the 17 scenes between D2 and free space.** In beside scenes it gained seeds 0, 5, 10, 40 and 44 over D2 and lost none (a sign test gives p of about 0.06, and the intervals overlap). Of D2's 15 beside scenes with no grasp, the same 6 the probe found get a reachable grasp, but only 2 succeed: 3 fail the grasp, on 2 of them closing on nothing, and 1 finds no plan. The other 3 gains had been failed grasps under D2. Open and hidden scenes do not change.

**No collision, which says less than it sounds.** None of the 110 trials collided and no planned path collided in ground truth. A replay found 16 executed trials whose approach or lift D2's own grid would have rejected, and 3 more (beside 18 and 25, hidden 18) made corrections only the loosening allowed, so at least 19 trials actually used it: 10 succeeded, 9 failed the grasp. Zero collisions in 19 still allows a true rate up to about 17%. These are also the seeds the loosening was diagnosed on, not held-out ones.

**On held-out seeds.** The same three policies on 50 beside seeds the loosening was not diagnosed on, 100 to 149, at commit e97b8c8 with the approach fix, without the oracle (`results/heldout-beside/`):

| | D2 | Fingers in unknown space | All unknown space free |
|---|---|---|---|
| Success | 29 (44% to 71%) | 32 (50% to 76%) | 38 (63% to 86%) |
| Collisions | 0 (0% to 7%) | 0 (0% to 7%) | 6 (6% to 24%), all in the planned path |

These seeds are easier than 0 to 49 for every policy. The loosening gained seeds 106, 117 and 141 and lost none. In 13 executed trials its run differed from D2's, in outcome or in the planner's collision checks, so at most 13 used it, and none collided.

Over both sets, 100 beside scenes: D2 succeeds in 49 with no collision, the fingers-only loosening in 57 with no collision (8 gained and none lost against D2, sign test p below 0.01), and all unknown space free in 75 with 11 collisions (6% to 19%), 10 of them already in the planned path. At most 32 trials used the loosening, and zero collisions in 32 still allows a rate up to about 11%. Taken together, the loosening is a real but modest gain that has not shown a cost, and most of the free policy's lead comes from letting the hand and the pre-grasp into unknown space, which is where its collisions come from.

## Baselines for the grasp module

The target spec in `docs/reframe.md` reports against a centroid-grasp baseline, with one ablation per module; the map and the planner had theirs, the grasp module none. Two variants now give it one (commit b2ccc4f, `GraspConfig.strategy`, off by default):
- **`grasp-centroid`:** the naive grasp published systems use as a baseline: one top-down grasp at the centroid of the seen points, closing across the narrower principal axis of the points projected onto the table, at the deepest height the palm allows. No other poses, no padding for the hidden side, no re-centering, no ranking.
- **`grasp-unranked`:** the stack's own candidates in random order. The ranking still runs, so the trial draws the same random numbers, and a child stream sets the order.

Same 110 seeds as the third evaluation, without the oracle, against its D2 rows (`results/grasp-baselines/`):

| Scenes | Stack | Centroid | Unranked |
|---|---|---|---|
| beside (50) | 20 (28% to 54%) | 11 (13% to 35%) | 18 (24% to 50%) |
| hidden (30) | 21 (52% to 83%) | 11 (22% to 54%) | 16 (36% to 70%) |
| open (30) | 24 (63% to 90%) | 13 (27% to 61%) | 22 (56% to 86%) |
| All (110) | 65 (50% to 68%) | 35 (24% to 41%) | 56 (42% to 60%) |

No variant collided.

**The grasp module matters; its ranking is not yet shown to.** The centroid grasp lost 31 seeds and gained 1 (exact McNemar p below 0.0001), worse in every scene type. Its losses are mostly no grasp at all: 58 of 110 trials, where the one pose fails IK or the map's check. In the open scenes, 22 of the 26 poses tried were blocked at the grasp pose, 15 of them by links other than the fingers, and 4 at the pre-grasp. Letting it fall back to shallower heights, as the stack's generator does, raises it from 35 to 43 of 110, so the single height explains a part of the gap and the rest of the generator the larger part. Unranked lost 14 and gained 5 (p of about 0.06). The direction favors ranking, mostly through failed grasps in hidden scenes (33 against 24 overall), but at this sample size it is not established.

## Correcting each camera against the table and the robot

Calibration error against the robot was the largest measured cause of failed grasps ("The grasp approach"), and registration cannot remove it, since it lines the cameras up with each other, not with the robot. A cell knows two things without ground truth: its table top is flat at a known height, and its robot has a known shape at the joint angles its encoders report. `mapping/self_calibration.py` (commit 9a88ee1, `CameraConfig.self_calibrate`, off by default) runs point-to-plane ICP of the points seen on the table against z = 0 and of the pixels seen on the robot against the robot's collision hulls posed by forward kinematics, before registration and mapping. A part with fewer than 100 matches sits out, and a correction over 5 cm or 3° is dropped.

Residual pose error over the same 110 trials, as the RMS displacement of points over the object area, median and 90th percentile (`results/self-calibration/residual.jsonl`):

| Camera | Before | Table only | Robot only | Both |
|---|---|---|---|---|
| Primary | 13.0 and 24.1 mm | 9.6 and 19.0 mm | 0.9 and 1.8 mm | 1.1 and 2.1 mm |
| Second | 15.9 and 27.5 mm | 11.1 and 26.7 mm | 0.3 and 0.6 mm | 0.6 and 1.1 mm |

The robot does nearly all the work: links 0 to 2 fill about 7,750 pixels of the primary camera's frame at the start pose. The table alone removes the height error but nothing horizontal, and it leaves the error worse than before in 29 of the primary camera's 110 trials. With both, no camera ended worse than before in any of the 220 calibrations, and the worst residual was 3.9 mm. Adding the table to the robot makes the residual slightly larger; why has not been traced.

Outcomes against the third evaluation's D2 rows, same seeds, at commit 9a88ee1 (a5237d2 with self-calibration, before the approach fix; `results/self-calibration/selfcal.jsonl`):

| Scenes | D2 | Self-calibrated | Gained and lost |
|---|---|---|---|
| beside (50) | 20 (28% to 54%) | 24 (35% to 61%) | 8 and 4 |
| hidden (30) | 21 (52% to 83%) | 24 (63% to 90%) | 3 and 0 |
| open (30) | 24 (63% to 90%) | 26 (70% to 95%) | 4 and 2 |
| All (110) | 65 (50% to 68%) | 74 (58% to 75%) | 15 and 6 |

No collisions. Early touches fell from 21 of 89 executed trials to 4 of 88, approach corrections from 11 trials to 3, and failed grasps from 24 to 14; trials with no grasp stayed at 20. The success gain is suggestive, not established (exact McNemar p of about 0.08). All six lost trials had a small residual after correction, 0.5 to 1.8 mm. Two of them fail with no calibration error at all, so D2's success there depended on its error; the other four succeed with no error and fail with the small residual, which has not been traced.

**On held-out seeds.** Seeds 200 to 239 of each scene type, at commit c44604b with the approach fix, without the oracle (`results/heldout-selfcal/`):

| Scenes | D2 | Self-calibrated | Gained and lost |
|---|---|---|---|
| beside (40) | 18 (31% to 60%) | 20 (35% to 65%) | 5 and 3 |
| hidden (40) | 26 (50% to 78%) | 32 (65% to 90%) | 7 and 1 |
| open (40) | 33 (68% to 91%) | 34 (71% to 93%) | 3 and 2 |
| All (120) | 77 (55% to 72%) | 86 (63% to 79%) | 15 and 6 |

No collisions. Early touches fell from 27 of 100 executed trials to 5 of 99, and failed grasps from 23 to 13. The held-out seeds repeat the first set's 15 gained and 6 lost. Over both sets, 230 scenes, self-calibration gains 30 and loses 12 against D2 (sign test p below 0.01), 160 successes against 142.

With self-calibration on both cameras and registration (`selfcal-twoview.jsonl`), two cameras get 33 of 50 beside scenes and 15 of 20 hidden ones, against 28 and 12 registered without it. That comparison also mixes in the guarded approach, which the registered runs predate. Against one self-calibrated camera, two win in beside scenes (33 against 24) and not in hidden ones (15 against 18 on seeds 0 to 19).

These numbers are optimistic for hardware. The robot model is exactly the geometry the simulated camera renders, and the robot's and the table's pixels come from the simulator's labels (they need not since: "No labels at all"). It adds about 2.3 s per trial with one camera and 4.5 s with two.

**Under realistic imperfections.** Commit 40d53cf adds imperfections for evaluation only (`ImperfectionConfig`, all off by default; with all off, 24 replayed trials match `heldout-200.jsonl` in every field but timing). Each is drawn once per trial with a random sign or direction:

| Imperfection | Size | Basis |
|---|---|---|
| Encoder offset, per joint | 0.5 to 1 mrad, about 1 mm at the hand | judgment, for a calibrated arm |
| Self-calibration's robot model, per link hull | scaled 1 to 2% about its middle and shifted 1 to 2 mm | judgment |
| Table | 2 to 3 mm off its believed height, tilted 0.2° | judgment |
| Depth scale | 0.2 to 0.5% long or short | judgment, a few millimeters at 1 m |

All four sizes are judgment calls, not measurements. The encoder figure assumes a calibrated arm; an uncalibrated one can be several times worse. The model mismatch perturbs each link on its own; a real robot's covers, cables and CAD error may be larger, smaller or systematic.

Residual error of the primary camera over the same 110 scenes, measured as in the table above (RMS displacement of points over the object area, median and 90th percentile), with the number of scenes left worse than no correction (`results/realism/residual.jsonl` and `residual-mismatch.jsonl`, written by `residual.py` and `residual_sweep.py` in the same folder). With depth bias the displacement counts where the biased points land. Before correction it is 13.0 and 24.1 mm, or 14.1 and 24.6 mm with depth bias:

| Imperfection | Table and robot | Worse than before |
|---|---|---|
| none | 1.1 and 2.1 mm | 0 |
| encoder | 1.3 and 2.3 mm | 0 |
| table | 3.4 and 4.7 mm | 0 |
| depth | 2.5 and 3.7 mm | 3 |
| model mismatch | 10.4 and 21.1 mm | 45 |
| all four | 11.6 and 20.6 mm | 36 |

The mismatch's size decides it: at half the size the residual is 5.4 and 11.1 mm (15 scenes worse), at a fifth 2.2 and 4.8 mm (1 scene worse). The shift does less harm than the scaling (6.2 and 10.2 mm alone, against 12.7 and 17.8 mm). A model 1 to 2 mm off per link becomes about 10 mm at the objects; the next subsection traces why.

End to end on seeds 200 to 239 of each scene type, with all four imperfections (`results/realism/realistic.jsonl`):

| Scenes | Default | Self-calibrated | Gained and lost |
|---|---|---|---|
| beside (40) | 18 (31% to 60%) | 20 (35% to 65%) | 4 and 2 |
| hidden (40) | 30 (60% to 86%) | 26 (50% to 78%) | 2 and 6 |
| open (40) | 30 (60% to 86%) | 31 (62% to 88%) | 5 and 4 |
| All (120) | 78 (56% to 73%) | 77 (55% to 72%) | 11 and 12 |

No gain was measured: 11 gained and 12 lost. The default barely notices the imperfections, 78 against its 77 without them, while self-calibration falls from 86 to 77 (p of about 0.06). Self-calibration's early touches rose from 5 of 99 executed trials without imperfections to 23 of 100, against the default's 34 of 102; failed grasps were 23 against the default's 24. One imperfection at a time, on the beside and hidden seeds only (80 trials each, against the default with the same imperfection):

| Imperfection | Default | Self-calibrated | Gained and lost |
|---|---|---|---|
| none | 44 | 52 | 12 and 4 |
| encoder | 44 | 54 | 12 and 2 (p 0.013) |
| table | 42 | 54 | 15 and 3 (p 0.008) |
| depth | 44 | 53 | 12 and 3 (p 0.035) |
| model mismatch | 44 | 48 | 8 and 4 (p 0.39) |

Encoder, table and depth errors each leave the gain in place; the model mismatch halves it, and with all four together none is left. No run had a collision or a false-free plan. Whether self-calibration helps a real cell therefore turns on how closely the robot model matches the robot as the camera sees it, which this simulation cannot answer.

**A fit that tolerates model mismatch.** Under model mismatch the error is almost all yaw. Over the 110 development trials the median error at the objects is 10.4 mm; taken one part at a time, yaw alone gives 9.5 mm, roll and pitch 0.4 mm and translation 1.7 mm, and the median yaw error is 0.97° (`results/robust-selfcal/`, `diag.py` and `diag.log`). The camera sees only links 0 to 2 (about 7,900, 14,500 and 16,300 pixels summed over five frames), which are close to surfaces of revolution about the first joint, and the table says nothing about yaw. The fit's weakest direction is yaw coupled with a sideways shift. Counting a turn by how far it moves a point 0.3 m away, that direction is 30 times weaker than the next; the ratio grows with that length, so it shows the ordering, not a fixed size. On 13 trials, mismatch on link 1 alone gives a median of 7.7 mm and on link 2 alone 7.8 mm, on link 0 alone 1.65 mm (`links.py` and `links.log`).

With `CameraConfig.self_calibration_prior` (commit 33e24f7, off by default; the `self-calibrated-robust` variants), the fit is a maximum a posteriori one. The correction, a turn about the camera center and a shift of it, is pulled toward zero by the calibration error the cell expects, 5 mm and 0.5° per axis, and the table and the robot each count as one measurement accurate to 1 mm, since a model error is shared by thousands of neighboring points instead of being independent per point. Where the cell measures the pose well, the data decide; along yaw, the camera stays near where it was believed to be. The old fit is unchanged when the option is off.

Residual error of the primary camera on the development seeds, as above (`results/robust-selfcal/residual.jsonl`):

| Imperfection | Old fit | Worse than before | Weighted fit | Worse than before |
|---|---|---|---|---|
| none | 1.1 and 2.1 mm | 0 | 1.5 and 2.5 mm | 0 |
| encoder | 1.3 and 2.3 mm | 0 | 1.5 and 2.5 mm | 0 |
| table | 3.4 and 4.7 mm | 0 | 2.8 and 3.8 mm | 0 |
| depth | 2.5 and 3.7 mm | 3 | 2.0 and 3.0 mm | 0 |
| model mismatch | 10.4 and 21.1 mm | 45 | 1.7 and 3.1 mm | 0 |
| all four | 11.6 and 20.6 mm | 36 | 3.3 and 4.5 mm | 0 |

In a perfect cell the weighted fit costs about 0.3 mm of median error, and its worst case rises from 3.9 to 5.5 mm. A depth bias still moves the camera's pose by about 5 mm, which the points' own bias mostly cancels.

End to end on two held-out sets of 120 scenes each, seeds 300 to 339 (run by the worker) and 200 to 239 (run after, as a confirmation; `heldout-300.jsonl`, `heldout-200.jsonl`), with all four imperfections. Gained and lost are against the column named, paired by scene and seed:

| Seeds | Default | Old fit | Weighted fit | Weighted against default | Weighted against old |
|---|---|---|---|---|---|
| 300 to 339 | 64 | 72 | 78 | 19 and 5 (p 0.007) | 10 and 4 (p 0.18) |
| 200 to 239 | 78 | 77 | 83 | 14 and 9 (p 0.41) | 11 and 5 (p 0.21) |
| Both, 240 | 142 | 149 | 161 | 33 and 14 (p 0.008) | 21 and 9 (p 0.04) |

And in a perfect cell, against the default and the old fit:

| Seeds | Default | Old fit | Weighted fit | Weighted against default |
|---|---|---|---|---|
| 300 to 339 | 66 | not run | 80 | 17 and 3 (p 0.003) |
| 200 to 239 | 77 | 86 | 83 | 13 and 7 (p 0.26) |
| Both, 240 | 143 | | 163 | 30 and 10 (p 0.002) |

No run had a collision or a false-free plan. With the imperfections, early touches fell from 32 trials to 12 on seeds 300 to 339 and from 34 to 6 on seeds 200 to 239, and approach corrections from 22 trials to 3 and from 22 to 4. The gain is clear on the first set and smaller on the second, where the default lost nothing to the imperfections (78, against its 77 without them). Pooled, the weighted fit beats both the default and the old fit. In a perfect cell it trails the old fit on seeds 200 to 239, 83 against 86 with 3 gained and 6 lost (p 0.51), which chance explains as well as its slightly larger residual does.

Caveats. The prior's sizes are the ones the simulator draws its calibration error from; on hardware they would come from the spread of the cell's own calibration. On every third development trial (`sweep2.log`), a prior half or twice as wide gave median residuals of 2.5 and 1.6 mm under model mismatch and 3.8 and 3.4 mm at the objects with all four imperfections, against the old fit's 10.4 and 11.6 mm over all 110, so it is not knife-edge; the narrower prior raises the perfect cell's median to 2.1 mm. The 1 mm surface accuracy was chosen on the same development seeds. Halving it for the robot or the table, trimming the worst 20% of robot residuals, ending the matching at 10 mm instead of 6 mm, or dropping the normal test each left the median under model mismatch between 1.6 and 2.0 mm. The second camera and the two-camera variants have not been run with the weighted fit. With the joint-state robot filter it gives the same results ("The robot filter from the joint state").

## The robot filter from the joint state

`mapping/robot_filter.py` (`CameraConfig.joint_state_filter`, off by default) removes from each depth frame the points within a margin of the robot's collision hulls, posed by forward kinematics at the reported joint angles. The rays of removed points still clear the space up to them. The hulls are what the camera renders and what self-calibration already holds, a margin on them is the same distance on every side, and the model mismatch imperfection applies to them. The planner's spheres would serve about as well: at 4 cm they cover the camera errors below as the hulls do at 5 cm, and with the hand near clutter they take fewer pixels of the target and the other objects together, 1 a frame against 6 (`results/joint-filter/`, `margin_coverage_spheres.txt` and `filter_errors_table.md`).

The camera's pose error sets the margin. Over 2000 errors drawn from the config, one frame of the parked arm keeps robot pixels in 47% of them at 2 cm, 13% at 3 cm, 1.9% at 4 cm and 0.1% at 5 cm (`margin_coverage.py` and `margin_coverage.txt`). Encoder error of 0.5 to 1 mrad changes the kept count by under 1%. The margin is 5 cm. From the parked pose it removes no target or other object, and at most a few table pixels. With the hand posed 18 cm above the target, which no trial senses from, it would take a mean of 1 target pixel and 5 pixels of other objects per frame.

The margin was first 4 cm. On seeds 300 to 339 that lost 2 of 120 trials without imperfections and 1 with them, because the camera errors of seeds 300 and 316 left 410 to 830 robot points across the five frames (`kept_points_margin40.py` and `.txt`), which blocked the shoulder links. At 5 cm both variants succeed on the same trials as the segmentation filter, 66 of 120 and 64 of 120 with realistic imperfections, with no collisions and no false-free plans. The 5 cm figures are not held out, since the margin changed after those losses. On seeds 200 to 239, run after, the filter again matches the segmentation filter with realistic imperfections, 78 of 120 with nothing gained or lost (`results/selfcal-joint-filter/jsf-realistic-200.jsonl`).

No image is taken while an object is held. A trial senses before its first grasp, and again only after the gripper opened on a failed one. With self-calibration on, the filter runs before the pose correction, so it still needs the wide margin. Filtering after the correction has not been built.

Self-calibration fits the pixels the robot filter removed (commit c5a9a4a, `SensorFrame.robot_mask`), so with the joint-state filter no step reads the segmentation image to find the robot (the `joint-state-filter-self-calibrated-robust` variants). In this cell that changes nothing. Over the 110 development trials under each imperfection, the 5 cm filter took no pixel that was not the robot's and missed none, and the residuals equal the segmentation's (`results/selfcal-joint-filter/residual.log`). End to end, 360 trials (seeds 300 to 339 and 200 to 239 with all four imperfections, 300 to 339 without) match the runs that read the segmentation image, in `robust-selfcal/heldout-300.jsonl` and `heldout-200.jsonl`, in every field but timing (`totals.py`, output in `analysis.log`). The exception is seed 328, where the filter took 7 or 8 table pixels and one map statistic moved in the sixth decimal (`seed328.log`). Against the joint-state filter alone, the weighted fit gains 19 and loses 5 on seeds 300 to 339 with the imperfections (p 0.007), 14 and 9 on seeds 200 to 239 (p 0.41), and 17 and 3 without them (p 0.003). The filter takes only the robot's pixels here because the camera sees only the links near the base and the table starts 15 cm in front of it. A real arm bolted to its table would put table pixels inside the margin and into the robot's part of the fit, which has not been measured.

## Finding the target without labels

By default the pipeline takes the target's points from the simulator's labels. `SegmentationConfig.geometric` (commit 8d7afc8, off by default; the `geometric-segmentation` variants) finds them from geometry instead, as a real cell must. `segment_target_mask` keeps only the points more than 5 mm above the believed table height, splits them into clusters 1 cm apart and takes the cluster nearest a hint. The hint stands for a click or a detector's box: the target's center of mass moved 2 cm in a random horizontal direction, drawn from its own stream so that no other draw changes. Each trial records the segment's precision and recall against the labels.

On seeds 200 to 239 it halved success (`results/geometric-segmentation/`):

| Scenes | Labels | Geometry | Gained and lost | Labels, with imperfections | Geometry, with imperfections | Gained and lost |
|---|---|---|---|---|---|---|
| beside (40) | 18 | 11 | 0 and 7 | 18 | 9 | 0 and 9 |
| hidden (40) | 26 | 15 | 1 and 12 | 30 | 15 | 0 and 15 |
| open (40) | 33 | 16 | 0 and 17 | 30 | 17 | 0 and 13 |
| All (120) | 77 | 42 | 1 and 36 (p below 0.001) | 78 | 41 | 0 and 37 (p below 0.001) |

The table causes nearly all of it. The believed height is fixed, but the camera's calibration error tilts and shifts where the measured table lands by more than 5 mm, so part of the table rises above the cut, joins objects into one cluster, and the target's cluster takes in the table. That happened in 52 of the 120 trials (56 with imperfections), and every one of them ended without a grasp, where the labels succeeded in 35. In the other 68 the segment is clean, with precision 0.99 or above, and geometry succeeds as often as the labels, 42 times each (41 against 43 with imperfections). No cluster held another object without the table, and no run had a collision or a false-free plan, so no merged cluster reached the planner through D2's grasp exception. On the beside seeds 200 to 219, hints of 0, 2 and 4 cm gave the same 5 successes, since the table decides those trials.

With self-calibration first (`geometric-segmentation-self-calibrated` in `evaluation/run.py`), no cluster took in the table, with precision 0.99 or above in every trial, and geometry succeeds in 84 against the labels' 86 (1 gained, 3 lost, p 0.63). Segmenting from geometry therefore needs a table the camera agrees with: a corrected camera, or a table found in the cloud itself.

**Fitting the table's plane.** With `SegmentationConfig.fit_table_plane` (commit 60ff387, off by default; the `geometric-segmentation-plane` variants), `grasping/table_plane.py` finds the table in the cloud before clustering: RANSAC with a fixed seed over the points within 5 cm of the believed height, keeping only planes tilted less than 5°, then least squares on the inliers twice, falling back if that leaves the plane tilted 5° or more. The 5 mm cut is then taken above that plane. With fewer than 100 points on any plane it falls back to the believed level one. Nothing was tuned after the first development run (`results/segmentation-plane/`):

| Seeds | Labels | Plane fit | Gained and lost |
|---|---|---|---|
| 200 to 239 | 77 | 76 | 1 and 2 |
| 200 to 239, with imperfections | 78 | 75 | 1 and 4 (p 0.38) |
| 400 to 439, held out | 74 | 74 | 2 and 2 |
| 400 to 439, with imperfections | 77 | 80 | 4 and 1 (p 0.38) |

In all five plane runs, including the one below, no segment held more than 0.3% table points or any point of another object, median recall was 0.98 to 0.99 and the lowest 0.94, and no run had a collision or a false-free plan. Replaying the first look of the ten lost trials (`lost-trials.log`, written by `diagnose.py`): four planned the same grasp with its closing axis turned by 180°, which is the same grasp for parallel fingers but another wrist pose and path; one planned the identical grasp and still failed; in four the grasp moved by 7 to 44 mm or no plan was found; and one found no plan for a reason not traced. In those four the segment lost 2 to 6 mm at its base, as a 5 mm cut above a plane fitted a little high would do, but two trials whose grasp did not move lost 3 mm too, so the replays do not show that the cut moved the grasps. The model of the held object during transfer still cuts at the believed height, and with no table in view a large flat top within 5 cm of the believed height would be taken for the table.

The closest the simulation gets to a real cell, all four imperfections with the weighted self-calibration and plane-fit segmentation (`geometric-segmentation-plane-robust-realistic`), succeeds in 81 of 120 on seeds 400 to 439. Its self-calibration still takes the robot's pixels from the segmentation image. Run with the robot's pixels from the joint-state filter and the table's from geometry as well, it gets 82 ("No labels at all", below). With labels in place of the segmenter it gets 82 (0 gained, 1 lost), and the default with the same imperfections 77 (8 gained, 4 lost against it, p 0.39). On these seeds the weighted fit itself gains 9 and loses 4 against the default (p 0.27), a smaller gain than on seeds 300 to 339.

**No labels at all.** Self-calibration still took its table points from the labels. With `CameraConfig.table_from_geometry` (commit 72185cc, off by default), it crops the points the robot filter left to the table's footprint, fits the table's plane with `grasping/table_plane.py` and keeps the points within 5 mm of it. Over 110 development scenes with realistic imperfections, the weighted fit then leaves 3.42 mm of error at the objects against 3.43 mm with the labels, and in a perfect cell 1.63 mm against 1.64 mm; no scene differs by more than 0.16 mm (`results/no-labels/calibration.log`). Of the points taken for the table, 0.1% are something else by the labels, at most 0.21% in a scene.

With that, the joint-state filter and the plane-fit segmentation, no step reads the segmentation image (`no-labels-realistic`). The simulator still stands in for a person or a sensor in five places: the target hint is the target's true center of mass moved 2 cm, for a click or a detector's box; finger touches come from contact forces, for the arm's torque sensing; the encoders and the finger width have no noise beyond the encoders' fixed offsets; the camera tells a pixel with no surface behind it from one that lost its return, which a real sensor reports alike; and the robot model is the simulator's, perturbed by the model mismatch only where calibration and the robot filter use its hull, not in the planner's spheres or kinematics. On seeds 400 to 439 with realistic imperfections it succeeds in 82 of 120, against 81 with labels for the robot and the table (2 gained, 1 lost), 82 with labels everywhere (2 and 2) and the default's 77 (9 and 4, p 0.27). 117 of the 120 trials end as they did with labels for the robot and the table. With the 35 N grip as well it gets 83: against itself without the grip, 2 gained, both the mustard bottle, and 1 lost; against the default, 10 gained and 4 lost (p 0.18). No trial collided or planned a path that collided in ground truth. Most failures are `no_grasp`: 22 without the grip and 22 with it, against 14 and 13 failed grasps and 2 with no plan in each.

## Regrasping after a failed grasp

The reframe lists closed-loop execution as a gap. With `RegraspConfig.max_attempts` above one (commit af0b81c, the `regrasp` variant allows 3, off by default), the robot reads its finger opening after closing and after the lift. At 2 mm or less the fingers hold nothing: closed on air they meet. On a failure it opens the gripper, plans its way back to the start configuration on the transit grid, looks again with the same calibration error and fresh pixel noise, and plans a grasp that is not within 2 cm and 20° of one that failed. If it finds no way back, it stops rather than retrace down beside an object it may have knocked over.

The detector agreed with ground truth after the lift in all 112 attempts its worker measured: 37 failures (10 empty closes, 27 slips) and 75 holds, with a wide margin (failures read at most 1.0 mm, holds at least 32 mm, on a noise-free simulated encoder; on the merged code the largest failure reading is 1.5 mm, against the 2 mm threshold). It does not see an object dropped during the transfer, which happened in 5 of the 75 holds.

Three runs, each on the same 110 seeds against D2's 65. The worker's own run (af0b81c, before the approach fix) planned the way home on the approach grid and retraced the paths it came by only when that failed, and its second look replayed the first look's pixel noise as well as its calibration error: 70 of 110, 5 gained and none lost. The merge (920f9e4) moved the way home to the transit grid and made a missing way home end the trial; rerunning the 22 trials whose first grasp the detector saw fail (`results/regrasp/merged-rerun.jsonl`) gave 67 of 110, 2 gained. A checker then found that the second look's identical noise made it nearly a copy of the first, so it now draws fresh noise (d765881); rerun the same way (`results/regrasp/fresh-noise-rerun.jsonl`), regrasping gets 69 of 110, gaining beside 14, 26 and 47 and open 16 on the second attempt and losing none (sign test p of about 0.13). The 22 are the trials whose failure the detector saw; 2 more failed by dropping the object during the transfer. The other 88 trials never retry and end as they do in D2's run, so each total is D2's 65 plus the rerun's gains. In the last run, 10 of the 22 stopped because no grasp was left: 9 on the second look and 1 on the third. In 4 of those the first attempt had knocked the mustard bottle onto its side; in the rest the object had not moved and no reachable grasp remained once those near the failed one were skipped. No trial collided, and no planned path, the way home included, collided in ground truth. Regrasping costs about 24 to 29 s in each trial that retries. It stays a null result: the detector works, and a second attempt sometimes succeeds, but too rarely to tell from chance on these seeds.

## Why the mustard bottle's grasps fail

The mustard bottle ends in `grasp_failed` in 138 of its 273 held-out trials, far more often than the other targets. Its 50 distinct `default` scenes on seeds 200 to 239 and 300 to 339 were replayed with the fingers' contacts and the bottle's motion recorded, and every replay closed at the same width as its record. 30 failed: 2 closed on air, 24 dropped the bottle during the lift and 4 later.

Then each quantity was changed alone on the same 50 scenes. The plan stays the same, so only the physics differs.

| Where the fingers closed | Trials | Default | 35 N per finger | 15 N per finger | Half joint speed | Finger friction 1.0 | Half the mass |
|---|---|---|---|---|---|---|---|
| Middle of the body | 24 | 17 | 22 | 20 | 15 | 11 | 21 |
| Neck or cap (above 15.5 cm) | 12 | 3 | 7 | 6 | 4 | 0 | 7 |
| Over 3.3 cm toward one end of the wide face | 7 | 0 | 1 | 1 | 1 | 0 | 1 |
| Across the 9.5 cm axis | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| On air | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| All | 50 | 20 | 30 | 27 | 20 | 11 | 29 |

The causes, in the order of what they explain:

- **The simulated hand grips weakly.** Menagerie's finger actuator is a spring, so even scaled by 10 it presses with 250 N per meter of opening: about 14 N per finger at the median width the replays closed at on its body, 5.45 cm, and 10 N on its neck. The Franka Hand's manual (R50010 1.2, section 5.1) lists "Grasping (continuous) force adjustable" as 30 to 70 N. It marks the travel speed as per finger but not the force, so the force likely counts both fingers, and the spring gives the hand about 27 N, just under that range. At 35 N per finger 10 failures became successes and no success was lost. At 15 N, close to the spring's 14 N, 7 became successes. A held force equal to what the spring gave at each trial's closing width, 9.5 to 13 N, rescued 5 of those 7, and the spring with the same extra second of closing rescued none of the 10 (`results/mustard/checker-probes/`). A force that holds steady as the bottle settles matters more than its size or the longer close.
- **One view misjudges the bottle's shape.** One camera sees one side of a bottle that is 9.5 cm across its wide face and 5 to 5.8 cm thick. 7 failed grasps closed more than 3.3 cm from the middle of the wide face, toward one end. 5 more closed with the fingers across the 9.5 cm axis: 4 of them high on the bottle, 7.9 to 14.8 cm up, where they closed at 5.5 to 7.5 cm, and one on almost nothing; all 5 lost the bottle in the lift. Force does not help these 12: 1 succeeded at 35 N. With a second view as well as 35 N, 10 of the 12 succeeded, and 39 of the 50 against 30 with one view at 35 N. The second view changes which grasp is chosen in other scenes too: against one view at 35 N it gained 16 and lost 7.
- **The collision shape is a convex hull.** The hull is 5.8 cm thick where the bottle's waist is 5.0 cm, and it turns the step under the neck into a cone. With the bottle split into 19 convex parts (CoACD, threshold 0.02) the camera and the physics both change, and 25 of 50 succeeded at the default force and 33 at 35 N (5 gained and 2 lost against the hull at 35 N). The default is unchanged. The split that `scripts/fetch_assets.py` would make (threshold 0.05) has 3 parts and was not tried.
- **Motion and mass are not the cause by themselves.** Half the joint speed gained 4 and lost 4. The mass of 603 g is YCB's published figure (Calli et al. 2017, Table 1), so halving it only shows that holding is limited by force.

Friction does not explain the failures either. MuJoCo takes the larger of the two coefficients, 1.5, and at 1.0 only 11 of 50 succeeded. No real value was measured.

**The fix for the force.** `GripperConfig.grip_force` holds a set force per finger once the fingers have closed, down to an opening of 1 cm. It is off by default; the `grip-force-35` variant sets 35 N, which is in the manual's range on either reading. Against `default` on the same seeds (`results/mustard/`):

| Seeds | `default` | `grip-force-35` | Gained | Lost | Mustard bottle |
|---|---|---|---|---|---|
| 200 to 239, development | 77 of 120 | 82 of 120 | 5 | 0 | 9 to 13 of 23 |
| 500 to 539, not run before | 77 of 120 | 81 of 120 | 4 | 0 | 7 to 11 of 21 |

All the gains but one (a sugar box) are the mustard bottle. No trial collided. The exact McNemar p is 0.06 and 0.13, so neither set alone rules out chance, though neither lost a trial. Making 35 N the default would change every held-out number above, which has not been done.

## Completing the target's hidden side

One camera sees one side of the target, and on the mustard bottle that put 12 of 50 failed grasps near one end of its wide face or across it ("Why the mustard bottle's grasps fail"). With `GraspConfig.symmetry_completion` (merged in bad899e, off by default), `grasping/shape_completion.py` mirrors the target's points through a vertical plane before grasps are proposed, after Bohg and others' "Mind the gap" (ICRA 2011). It tries 147 planes, turned up to 45° from the camera's view of the target and 0 to 10 cm behind the seen points. A plane loses when mirrored points would have been seen in front of a measured surface, ties go to the smallest completed footprint, and some mirrored point must lie within 1 cm of a seen one. The completed points only feed grasp proposal; the map and the reachability checks are unchanged.

The last rule was added after the first development run, in which planes far behind the target won by hiding the copy where no depth reading could contradict it. That run gained 11 and lost 10 against the default on seeds 200 to 239 (78 against 77); with the rule, 82 against 77 (11 and 6, p 0.33). Because the rule was chosen on those seeds, it was then run once on seeds 500 to 539, unchanged: 79 against the default's 77 (7 gained, 5 lost, p 0.77), and with the 35 N grip 82 against 81 (7 and 6). No trial collided (`results/symmetry/`).

It helps the mustard bottle on both seed sets, 9 to 14 of 23 and 7 to 11 of 21, and moves the middle of its footprint from a median 23 mm off the true middle to 14 mm. On the other four targets the middle barely moves, and they gain nothing or lose a little. Over all targets it is not distinguishable from chance, so it stays off. The first planned grasp moved by more than 1 cm or 20° in 47 of 120 development trials, so the option changes many outcomes in both directions for little net effect.

## The decided stack

On 2026-12-26 the owner gave the agent the open decisions. `config.decided_stack()` turns on, over the original defaults, what the evidence favored:

- **The weighted camera self-calibration**, the one part with a clear gain: over 240 held-out scenes with realistic imperfections, 161 against the default's 142 (p 0.008; "A fit that tolerates model mismatch").
- **The robot filter from the joint state, and the table and the target found from geometry.** Neither changes success (78 against 78; 82 against 81), but together they remove every read of the simulator's labels, which a real cell does not have. With equal results, the version a real cell can run wins ("The robot filter from the joint state", "No labels at all").
- **A held grip force**, first 35 N per finger, within the hand's rated force: 9 gained and none lost over 240 scenes, nearly all the mustard bottle ("Why the mustard bottle's grasps fail"). It then lost light, round objects the stack had not seen ("Objects the stack was not developed on"), and a study of three forces on both object sets lowered it to 15 N ("Choices settled before the confirmation"). The results in this section were measured at 35 N.
- **The fingers allowed into unknown space**, the loosening of D2 the owner list describes, chosen inside the preset as the next paragraph but one describes.

`StackConfig()` keeps the original defaults so that every recorded run replays. The variants `decided` and `decided-realistic` run the preset in a perfect cell and with the imperfections; `decided-grip-force-35` and `decided-realistic-grip-force-35` run it at 35 N, as measured here. Without the fingers loosening it is the `no-labels-grip-force-35-realistic` run above, 83 of 120 on seeds 400 to 439 against the default's 77 (10 gained, 4 lost, p 0.18). To undo a part, remove its line from `decided_stack`.

**The fingers in unknown space.** The loosening was tried inside the preset on the development seeds 200 to 239 with realistic imperfections, with the rule that it stays only if it gains with no collision (`results/decided/dev-200.jsonl`). It succeeded in 96 of 120 against 89 without it: 8 gained and 1 lost (p 0.04), 6 of the gains in beside scenes, which went from 21 to 27. No trial collided and no planned path collided in ground truth. The hand touched the target before closing in 7 trials against 3. It joined `decided_stack` in commit 489885c. In that file `decided-realistic` names the preset before the loosening, today's `no-labels-grip-force-35-realistic`, and `decided-fingers-in-unknown-realistic` the preset with it. Against the default with imperfections on the same seeds the preset gains 21 and loses 3 (96 against 78), but those seeds also chose its parts, so the held-out run below is the measure.

**Held out.** Seeds 600 to 679 had not been used by any run. The preset against the original defaults, 240 scenes each (`results/decided/`):

| Cell | Scenes | Default | Decided | Gained | Lost | McNemar p |
|---|---|---|---|---|---|---|
| Realistic imperfections | open | 56 | 61 | 7 | 2 | 0.18 |
| | hidden | 53 | 61 | 11 | 3 | 0.06 |
| | beside | 28 | 46 | 20 | 2 | 0.0001 |
| | all | 137 | 168 | 38 | 7 | below 0.0001 |
| Perfect | open | 54 | 59 | 6 | 1 | 0.13 |
| | hidden | 52 | 59 | 10 | 3 | 0.09 |
| | beside | 30 | 44 | 17 | 3 | 0.003 |
| | all | 136 | 162 | 33 | 7 | below 0.0001 |

No trial collided and no planned path collided in ground truth. With the imperfections the preset fails fewer grasps than the default (32 against 53) and more often finds one (32 trials without a grasp against 44); 8 trials found no plan against 6. The mustard bottle gains most, 47 against 26 of its 75 trials, then the soup can, 28 against 22 of 35. The sugar box and the foam brick barely change. Neither stack does worse with the imperfections than without them on these seeds (168 against 162, p 0.26; 137 against 136), so at these sizes the camera's own pose error, present in both cells, likely matters more than the four imperfections.

**Regrasping inside it.** With up to three grasp attempts (`decided-regrasp-realistic`), the preset gains and loses nothing on the development seeds: 96 of 120 either way (`results/decided-regrasp/dev-200.jsonl`). The gripper saw 5 of the 8 failed grasps and no retry succeeded. 5 of the 8 held the object after the lift and lost it later, during the transfer, which the width check after the lift cannot see. The 118 trials with at most one attempt match the run without regrasping in outcome and in every count but one: hidden 224 saw its failure, then found no plan for a second grasp, which added 100 collision checks. Regrasping stays off.

## How far the cell can drift

How fast does success fall when the real cell is worse than the stack believes? The variants `default-realistic-2x` and `decided-realistic-2x`, and the same with `3x`, multiply every realistic imperfection and the true camera pose error by two or three (commit a13d4eb). The stack keeps believing the original sizes: `ImperfectionConfig.extrinsic_error_scale` grows the pose error after it is drawn, so the weighted self-calibration's prior stays at 5 mm and 0.5°. Seeds 600 to 639, 120 scenes per row (`results/robustness-curve/`; the first two rows are those seeds of the held-out runs above):

| Cell | Default | Decided | Gained | Lost | McNemar p | Collided, default and decided |
|---|---|---|---|---|---|---|
| Camera pose error only | 64 | 77 | 16 | 3 | 0.004 | 0 and 0 |
| Realistic | 65 | 86 | 24 | 3 | below 0.0001 | 0 and 0 |
| Twice as bad | 53 | 74 | 25 | 4 | 0.0001 | 4 and 2 |
| Three times as bad | 29 | 45 | 23 | 7 | 0.005 | 6 and 2 |

The preset stays ahead by 13 to 21 scenes at every size, and its failures change in kind. From realistic to three times as bad, the default fails more grasps (30, 39 and 60), while the preset's failed grasps stay level (17, 17 and 16) and it more often finds no plan (0, 9 and 31) or no grasp (17, 18 and 26). Where the default acts and fails, the preset more often declines to act. Why its planning fails at three times was not traced. Collisions appear at twice the sizes, and so do planned paths that collide in ground truth: 4 and 2 of them, then 8 and 2 at three times. Self-calibration drops a correction that moves the cloud more than 5 cm or turns it more than 3° (`mapping/self_calibration.py`); how often the three-times draws hit that limit was not counted. The preset got 77 in the perfect cell and 86 with imperfections on these 40 seeds, a gap the full 80 seeds shrink to 162 against 168, so a single row here carries about that much noise.

## Objects the stack was not developed on

Every target so far came from five objects, and the mustard bottle's failures shaped the grip force. Eight more YCB objects now form a second target set (`--object-set held-out`, commit 3898f92): the gelatin box, banana, apple, lemon, orange, large marker, tennis ball and Rubik's cube, with masses from Calli et al. 2015 in IEEE Robotics & Automation Magazine, Table 2, the source of every YCB object mass the scenes use (Sources). Each fits the 80 mm stroke from above as it rests; the pudding box and the tuna can do not and were left out. The banana gets convex parts, since its hull would fill the inside of its curve. Distractors, occluders and hidden objects stay the development ones, and development scenes are unchanged.

On seeds 700 to 739 with realistic imperfections (`results/heldout-objects/heldout-700.jsonl`), both stacks do far worse than on the development objects: the default succeeds in 48 of 120, and the preset before the fingers loosening in 41 (15 gained, 22 lost, p 0.32), with no collision. Per target, successes for the default, the preset and the preset with the hand's spring:

| Target | Trials | Default | Decided | Decided with the spring |
|---|---|---|---|---|
| Gelatin box | 5 | 0 | 0 | 0 |
| Banana | 17 | 6 | 2 | 8 |
| Apple | 18 | 10 | 14 | 14 |
| Lemon | 17 | 11 | 6 | 11 |
| Orange | 18 | 10 | 6 | 15 |
| Large marker | 17 | 0 | 0 | 0 |
| Tennis ball | 20 | 5 | 7 | 11 |
| Rubik's cube | 8 | 6 | 6 | 6 |

Replays found three causes:

- **The held force loses light, round objects.** The 74 decided trials that reached closing were rerun with the hand's spring in place of 35 N (`spring-grip-700.jsonl`). Their grasps and plans are the same, and the spring gains 24 and loses none: the orange 9, the banana 6, the lemon 5 and the tennis ball 4. With the 46 trials that never closed unchanged, that is 65 of 120 against the default's 48 (25 gained, 8 lost). This comparison was chosen after seeing the failures, so it is a diagnosis, not a confirmation. 8 of the 10 failed oranges closed at 50 to 58 mm on a 72 mm fruit and held it after the lift, so they were lost later, during the transfer; the replays put those grasps above the fruit's middle. That a steady force pushes the pads off a curved surface was a guess when this was written; later replays found that the simulator lets such grips creep ("Grips creep in the simulator").
- **Low objects cannot be grasped.** The marker, 19 mm tall, failed all 17 trials with either stack although segmentation found it (median recall 0.97). Every top-down grasp low enough to hold it was blocked in the map, while a scripted grasp at 12 mm lifts it in simulation, so the limit is the planner's collision model, not the hand. The gelatin box failed all 5, 4 of them with no grasp candidate at all: with the padding for its unseen side, its 73 mm side reads wider than the stroke allows ("Grasping thin objects").
- **Beside scenes found no grasp in 25 of 40** with either stack, against 12 on the development objects. The marker and the gelatin box account for part of that.

These objects have now served a diagnosis, so they count as development objects from here on. The grip force was then lowered to 15 N, a fix for low grasps was built and not adopted ("Choices settled before the confirmation"), and a third object set is kept untouched for the final check.

## Grasping thin objects

The marker never got a grasp because the planner's finger spheres met the table. Replays of seven marker scenes showed it at the grasp pose: the real fingertips end 9 mm below the grasp point, the spheres reach 15 mm, and padding and the 1 cm voxels add the rest, so the lowest top-down grasp that cleared the table sat at 34 mm, while a marker lying flat needs 10 to 19 mm. In other marker scenes the hand or the arm was blocked as well, by unknown space or by a tall neighbor under the raised arm; that also explains a grasp that only cleared at 76 mm.

`MapConfig.fingers_to_table_plane` (commit d04692f, off by default) changes only the approach, closing and lift. The voxels of the table's surface, those over its footprint whose center lies less than one voxel above it, leave the fingers' field, and the fingers' true collision shape must instead stay `finger_table_clearance`, 5 mm, above the higher of the believed table and the plane fitted to the cloud. The hand, the arm, transit and transfer keep every check, and anything that stands more than one voxel above the table still blocks the fingers. The 5 mm was set from the simulated cell's error budget (table height up to 3 mm, tilt and encoder error about 1 mm each) before any run and not tuned; it is not a hard bound.

On the held-out objects, seeds 700 to 739 with realistic imperfections, the decided stack with it succeeds in 60 of 120 against 40 without it: 20 gained and none lost (p below 0.0001), with no collision and no planned path that collided in ground truth (`results/low-grasps/`). The banana went from 2 to 14 of 17, the lemon from 6 to 10, the marker from 0 to 4; the other targets did not change. On the development objects, seeds 200 to 239, it changes nothing: 96 of 120 either way. Those held-out seeds had served the diagnosis, so this is not a confirmation. The gelatin box still gets no grasp: the 10 mm that `_thicken_hidden_side` adds for its unseen side makes its 70 mm reading 75 to 79 mm, over the 75 mm the stroke allows.

## Choices settled before the confirmation

Three choices were measured under rules, kept below as written, and one final run follows. The wide-grasp rule was committed before its runs (f579a5c). The grip and low-grasp rules were first committed in 194d2a7, on 2026-12-26 at 15:19, after their runs had started that morning. The scripts that started those runs carry the rules in their headers, but the scripts are not committed and were rewritten after a container restart, so the record cannot show that the rules came first. The grip rule's clause about the low grasps was committed after their first result was known. It did not apply. 15 N's lead over the spring is within chance under any rule, so the final confirmation, not this choice, is the test of the force.

- **The grip force** (`results/grip-study/run_dev.sh`): the hand's spring, 15 N and 35 N per finger, in the decided stack on the development objects, seeds 200 to 239, and on the held-out objects, seeds 700 to 739. The force with the most successes summed over both is kept if it has no collision; a tie goes to the lower force. If, with the low grasps adopted, that force then does worse than 35 N on the sum of the same two sets, 35 N stays.

  **Outcome: 15 N**, at 97 and 60 against the spring's 90 and 64 and 35 N's 96 and 40, with no collision and no planned path that collided in ground truth in any of the six runs. The low grasps were not adopted, so the last clause did not apply. On the held-out objects 15 N recovers most of what 35 N lost: the banana 5 of 17 against 2, the lemon 11 against 6, the orange 13 against 6 and the tennis ball 11 against 7; the gelatin box and the marker get no grasp with any force. On the development objects it keeps the mustard bottle at 17 of 23, against 18 with 35 N and 11 with the spring. Against the original defaults on the held-out objects it now succeeds in 60 against 48 (24 gained, 12 lost, p 0.07), where 35 N had 40. It joined `decided_stack` in commit 681a4db.
- **The low grasps** (`results/low-grasps/run_2x.sh`): they join `decided_stack` only if, in a cell twice as bad (as in "How far the cell can drift"), they add no collision and no planned path that collides in ground truth, on the held-out objects, seeds 700 to 739, and on the development objects, seeds 600 to 639. At twice the sizes the table's height error alone can reach 6 mm, more than the clearance.

  **Outcome: not adopted.** On the held-out objects in the cell twice as bad they succeeded in 51 of 120 against 38 (14 gained, 1 lost), but 3 trials collided and 2 planned paths collided in ground truth, against none without them: the marker in an open scene (seed 719), and the apple and the orange as the visible targets of hidden scenes (712 and 736), where the potted meat can was the hidden object. A later diagnosis replayed the three exactly (`results/low-grasps/collisions-2x/`, whose records log each contact). Only the marker's was about the clearance: its finger touched the table, which stood 6 mm above where the stack believed it. In the apple and orange scenes the hand grazed neighbouring objects, a box and a mug, at under 2 N. In both, the table fitted from the cloud sat 41 and 46 mm below the true one at the grasp, as the logs show. By the worker's report, which was printed and not saved, self-calibration had fitted corrections that moved the cloud 58 and 54 mm, over its 50 mm limit, so it discarded them and left the camera off by 17 mm and 2.8° and by 26 mm and 1.8°. Without the flag the same three trials found no grasp, so the flag turned a refusal into an attempt on a map it could not trust. By the worker's report, which the saved records do not label, a clearance of 12 mm avoids all three but keeps only 16 of the 20 gains at the realistic imperfections, losing all four markers (`gains.jsonl`). How often self-calibration discards its fit is being counted. The development half was stopped partway once the rule had failed (`results/low-grasps/STOPPED.txt`). `fingers_to_table_plane` stays off. A clearance that grows with the cell's expected table error might keep the gain seen at 1x without the collisions at 2x; that is for a later round, on seeds the confirmation does not use. These runs held 35 N.
- **Wide grasps** (added on 2026-12-28, before any of its runs): the gelatin box gets no candidate because the padding for its unseen side pushes its width past the stroke ("Grasping thin objects"), and a confirmation object, the pear at 66 mm, sits close to the same limit. A flagged change that lets such a grasp be tried joins `decided_stack` only if it gains with no new collision and no new planned path that collides in ground truth, on the held-out objects, seeds 700 to 739, and on the development objects, seeds 200 to 239, and loses nothing net on the development objects.

  **Outcome: not adopted.** The flag, `GraspConfig.padding_may_use_margin` (commit 09fe60d, off by default), keeps a grasp whose seen width fits with the 5 mm margin and whose padded width still fits the 80 mm stroke, and offers it after every other grasp. On the held-out objects it changed nothing, 40 against 40. On the development objects it gained 1 and lost none, 97 against 96: the foam brick in a beside scene (seed 232). No trial collided and no planned path collided in ground truth on either set. Read as asking for a gain on each set, the rule fails on the held-out objects; read as asking for a gain over both together, a single trial passes it. The agent takes the first reading. The flag was built for the gelatin box, which still got no grasp; one trial in 240 is not evidence; and its runs held 35 N, so adopting it would put a combination nobody ran into the confirmation.

  With the flag the gelatin box gets 18 candidates in each of its 5 scenes, against 18 in one before, and none is reachable (`stroke-padding/heldout-objects-700.jsonl` against `grip-study/heldout-objects-700.jsonl`). The worker's replays traced the blocks mostly to the fingers meeting the table, which is what the low grasps address, but that output was not saved (`stroke-padding/replays/README.txt`). With the low grasps as well, a rerun of the four scenes where the flag adds candidates grasped it in 3 (`replays/combo.jsonl`); the fifth scene gets no new candidate and failed with the low grasps alone (`low-grasps/heldout-700.jsonl`). The rerun was chosen after seeing these failures, so it is a lead for a later round, not a result.

  The worker also reported, from a replay whose output was not saved, something older than the flag: the guarded approach goes on when an object is wider than the open hand. Forced across the sugar box's 91 mm side, it pushed with 180 to 214 N of finger force without lifting the box, and since nothing but the target was touched, neither `collided` nor a ground-truth check records it. That worker saw the box slide about 30 mm; a second replay at the same forces saw it move 0 to 1 mm (`results/approach-stop/`). Grasps sized with no spare room would reach that case sooner, so a later round should make the approach stop there instead. The records cannot show whether a tight grasp met it, since they count the corrections the approach took, and it takes none when both fingers touch.

- **The final confirmation.** Then the decided stack as it stands runs once against the original defaults, both with realistic imperfections: on the confirmation objects (`--object-set confirmation`, commit ea73e5f), seeds 1000 to 1079, 240 scenes each, which no run has diagnosed or tuned on (one smoke test touched the set, described below); and on the development objects, seeds 800 to 839, 120 scenes each, which no run has used. The comparison is the paired one used throughout, with collisions and planned paths that collide in ground truth. Nothing in the stack changes after these results are seen, and whatever they show is the result. It started on 2026-12-28 at 17:16 UTC from a checkout pinned at commit 4517e37 (`results/confirmation/run.sh`), with the stack at 15 N, the fingers allowed into unknown space, and neither the low nor the wide grasps.

  The confirmation objects were run once before: the worker that chose them ran the default stack with realistic imperfections on seeds 900 to 902, 9 trials, seconds before committing the set (`results/confirmation-objects/smoke-900.jsonl`). Its commit message says the objects were chosen without running the stack for success; the objects were picked on their meshes, settling and scripted grasps, but this run did record outcomes: 4 successes, 4 trials with no grasp (the fork twice, the screwdriver once, the cups once) and 1 failed grasp (the strawberry). A checker read them on 2026-12-28. Nothing in the stack or the set changed because of them, and the confirmation's seeds do not include 900 to 902.

## Grips creep in the simulator

A worker replayed the 13 grasps of the 15 N study that failed after holding the object through the lift, 2 on the development objects and 11 on the held-out objects, with 13 successes alongside (`results/transfer-drops/`, commit 2276387). Each restarted from its state after the lift with only the transfer changed (`cf15.jsonl`):

| Transfer | Failures that now held, of 13 | Successes still held, of 13 |
|---|---|---|
| As recorded | 0 | 13 |
| Arm held still | 0 | 12 |
| Half speed | 0 | 10 |
| Quarter speed | 0 | 5 |
| Acceleration limited to 2 rad/s² | 0 | 12 |
| Only the base joint turning | 4 | 13 |
| MuJoCo's noslip solver, 10 passes | 11 | 13 |
| `impratio` 100 | 8 | 13 |

The object slides out of fingers that do not move. With the arm held still it drops all the same, and slower transfers lose more, since the object has longer to slide. MuJoCo's soft contacts let a loaded contact slip slowly even inside the friction cone; the noslip passes remove that slip and keep the cone. So most of these drops come from the simulator, not from the motion. In full replays with noslip on, sensing and planning included (`full15.jsonl`), 12 of the 13 drops became successes, all 13 successes stayed, 2 of 7 grasps that failed during the lift succeeded, and nothing collided. At 35 N the same holds for 30 such drops pooled from three earlier runs of the decided stack (`decided/dev-200.jsonl`, `decided/heldout-600-realistic.jsonl` and the `decided-realistic` arm of `low-grasps/heldout-700.jsonl`), with a sample of 26 successes on the same targets alongside (`picks.json`): noslip on the transfer alone held 29 of the drops and all 26 of those successes, while 70 N held none of the drops and lost 11 of the successes (`cf.jsonl`).

`PhysicsConfig.noslip_iterations` turns the passes on (commit 2276387, merged in 4e2cb14). It is 0 by default, as in every recorded run. It changes the simulated world, not the robot, so it is not part of the stack. No real hand's slip was measured, so noslip removes a known effect of the simulator and says nothing about what hardware would do.

Every comparison so far ran both of its arms in the same simulator, so the pairs stay fair, but light and curved objects likely succeed less often than they would without the creep, and the grip study's ranking may partly reflect it.

**Written before any result of the final confirmation was seen.** Two runs follow it. Neither changes the stack, and both are reported beside it, not in its place:

- **The confirmation without creep:** its 720 trials again with noslip on in both arms (`default-noslip-realistic`, `decided-noslip-realistic`), to show whether its result depends on the friction model.
- **The grip study without creep:** the spring, 15 N and 35 N with noslip on (`decided-spring-noslip-realistic`, `decided-noslip-realistic`, `decided-grip-force-35-noslip-realistic`), on the development objects, seeds 200 to 239, and the held-out objects, seeds 700 to 739. If another force wins there under the grip study's rule, the choice goes to the owner, since the confirmation will have been seen by then.

## Giving up a grasp the hand would have to force

`ApproachConfig.give_up_when_pressing` (commit 2b70186, merged in a61aaef, off by default) answers the wide-object case above. On the approach's last descent, the one after its three shifts or after a shift is ruled out, a finger pressing harder than 35 N while the hand is still 3 mm or more short of the grasp makes the hand back out along the approach line, without closing or lifting. The attempt counts as a failed grasp (`detected_failure` "gave_up"), so regrasping, when on, moves to the next candidate. The 35 N is half the Franka Hand's 70 N continuous grasp force, chosen before any measurement so that it stays within the rating whether that figure counts one finger or both. The check also runs while the arm settles at the end of the descent.

In the forced sugar box replay, at three offsets, the hand without it pressed with 180 to 214 N and stopped 30 to 33 mm short, and with it backed out at 36 to 38 N; the arm stops one simulation step after crossing the limit (`results/approach-stop/`, whose output was printed and not saved). Replays of the 7 development trials at 15 N that took three corrections or touched the target early, 5 successes and 2 failures, ended the same with the flag on: it stopped none of them, and their fingers pressed with 3.5 to 14 N on the way down. The variant is `decided-approach-stop-realistic`.

**Written before its run.** After the noslip runs, `decided-approach-stop-realistic` runs on the development objects, seeds 200 to 239, and the held-out objects, seeds 700 to 739, paired with the 15 N records of the grip study (`decided-grip-force-15-realistic`). It joins `decided_stack` if it adds no collision and no planned path that collides in ground truth, and loses at most 2 successes net over the 240 trials, since it trades a few grasps a real hand could not make safely for not pressing past the hand's rating. Joining after the confirmation, it would be a change the confirmation does not cover.

## Self-calibration that discards a right fit

Self-calibration discards its fit when the correction would move the cloud's centroid more than 50 mm or turn the camera more than 3°, on the view that so large a correction means the match went wrong. A worker replayed only the sensing and self-calibration of the decided stack on the robustness curve's development seeds 600 to 639, matching the runner's scenes and noise, and joined them with the recorded outcomes at 35 N (`results/selfcal-rejections/`, `analyze.txt`):

| Cell | Fits discarded, of 120 | Seeds | Error at the objects when discarded, median | Had they been applied | Applied would be worse |
|---|---|---|---|---|---|
| Realistic | 0 | 0 of 40 | | | |
| Twice as bad | 24 | 8 of 40 | 52.9 mm | 13.6 mm | 0 of 24 |
| Three times as bad | 54 | 18 of 40 | 60.4 mm | 16.4 mm | 0 of 54 |

The error is the camera's root mean square pose error over the area where the objects stand. Every discarded fit was right, and the stack acted on a camera it had measured as off by several centimeters. Those trials succeeded in 2 of 24 and 5 of 54, against 72 of 96 and 40 of 66 where the fit was kept, and they hold every collision and every planned path that collided in ground truth in those cells: 2 each. The same scenes in the realistic cell succeeded in 14 of the 24 and 38 of the 54, but the discarded trials also drew larger camera errors, so how much the discarding itself costs needs a full run. In the realistic cell nothing was discarded, so the final confirmation does not touch this.

`CameraConfig.self_calibration_wide_limits` (commit 5503571, merged in 6fc10a0, off by default) raises the limits to 150 mm and 6°, so that a grossly failed match is still discarded; the largest fits seen were 90 mm and 3.6°. In the same replays it discards nothing, leaves the camera worse in no trial, and brings the error at the objects to 14.8 mm at the 90th percentile in the cell twice as bad, against 52.3 mm without it; in the cell three times as bad, 25.6 mm against 75.7 mm (`step3.jsonl`). The new limits are the worker's judgment, not tuned on outcomes, and what they would let through after a match that truly failed was not seen.

**Written before its run.** After the approach give-up run, the decided stack with and without the wide limits runs on the development objects at seeds 1100 to 1139, which no run has used, in the realistic cell and the cells two and three times as bad (`decided-realistic`, `decided-realistic-2x` and `decided-realistic-3x` against their `decided-wide-calibration-realistic` twins, 720 trials, `results/selfcal-rejections/run.sh`). The wide limits join `decided_stack` if, summed over the 2x and 3x cells, they gain more trials than they lose, with no more collisions and no more planned paths that collide in ground truth than without them, and if they lose no trial in the realistic cell. Joining after the confirmation, they would be a change the confirmation does not cover.

## How these were checked

For each pair of questions, two reviewers answered without seeing a draft, and the decisions follow where they agreed. Then a red team argued for the rejected options and a checker tested every claim against its source.

For D1 and D2, both reached a thresholded map first and unknown space treated as occupied with exceptions, and both found the clamping-floor problem on their own. A third reviewer argued for every rejected option, and a fourth checked the math, the quotes and the consistency with the reframe. Their corrections are folded in: v2 became conditional, and its path scores moved from per-edge sums to the union of swept voxels; the robot filter and the cell model were added; the grasp exception was narrowed to the target's own shadow and extended through retreat; several overstated claims about search and calibration were cut.

For D3, both reviewers chose the joint-space sampler, both read D2's phases as the mode structure that makes reading C unnecessary, and both measured that the samplers cover within a few percent of each other in 7 dimensions. For D4, both chose the same robot, simulator and object set and ran each piece, as described above. The red team and checker for D3 and D4 led to: a decision rule with confidence intervals, a fair node-check policy, end-biased samples at both ends of each query, a lazy edge cache keyed by setup and grasp, honest reasons for writing the PRM and the collision check, friction grasps in evaluation, depth from collision geometry, a harder noise model, a false-blocked oracle, and corrected or narrowed claims about the reviewers' runs.

### Rerunning the paired comparisons

The gains, losses and McNemar p-values between two variants run on the same seeds can be recomputed from the result files with `python -m robust_manipulation.evaluation.compare` (commit 330eaf7). It does not compare one variant across two code versions, such as the reruns in "Third evaluation", since it pairs trials by variant name and refuses two records of one trial that disagree. It pairs two variants' trials by scene type and seed, pools the files it is given, refuses two records of one trial that disagree, and lists the seeds gained and lost. The result files are not committed; these are the inputs that reproduce the figures above.

| Claim | Files under `results/` | `--baseline`, `--variant` |
|---|---|---|
| Self-calibration, first 110: 74 against 65, 15 gained, 6 lost | `eval-sixth.jsonl`, `self-calibration/selfcal.jsonl` | `default`, `self-calibrated` |
| Self-calibration, held out: 86 against 77, 15 and 6 | `heldout-selfcal/heldout-200.jsonl` | `default`, `self-calibrated` |
| Self-calibration, both sets: 30 and 12, p 0.008 | the three files above | `default`, `self-calibrated` |
| Centroid grasp: 35, 1 gained, 31 lost | `eval-sixth.jsonl`, `grasp-baselines/grasp-baselines.jsonl` | `default`, `grasp-centroid` |
| Unranked grasps: 56, 5 and 14, p 0.064 | the same two files | `default`, `grasp-unranked` |
| Fingers in unknown space, beside: 25 against 20, 5 and 0 | `eval-sixth.jsonl`, `fingers-in-unknown/eval-fingers.jsonl` | `default`, `fingers-in-unknown` |
| The same over 100 beside seeds: 57 against 49, 8 and 0 (the `beside` row) | those two and `heldout-beside/beside-100.jsonl` | `default`, `fingers-in-unknown` |
| Regrasp with fresh noise: 4 gained, none lost, p 0.13 | `eval-sixth.jsonl`, `regrasp/fresh-noise-rerun.jsonl` | `default`, `regrasp` |
| Self-calibration with realistic imperfections: 77 against 78, 11 gained, 12 lost | `realism/realistic.jsonl` | `default-realistic`, `self-calibrated-realistic` |
| One imperfection at a time, for example the encoder: 54 against 44, 12 and 2 | `realism/single-default.jsonl`, `realism/single-selfcal.jsonl` | `default-encoder-error`, `self-calibrated-encoder-error` |
| Model mismatch alone: 48 against 44, 8 and 4 | `heldout-selfcal/heldout-200.jsonl`, `realism/single-selfcal.jsonl` | `default`, `self-calibrated-model-mismatch` |
| Weighted self-calibration with realistic imperfections, seeds 300 to 339: 78 against 64, 19 gained, 5 lost | `robust-selfcal/heldout-300.jsonl` | `default-realistic`, `self-calibrated-robust-realistic` |
| The same on seeds 200 to 239: 83 against 78, 14 and 9 | `robust-selfcal/heldout-200.jsonl`, `realism/realistic.jsonl` | the same |
| Both sets: 33 and 14, p 0.008; against the old fit, 21 and 9 (`--baseline self-calibrated-realistic`) | the three files above | the same |
| Weighted self-calibration in a perfect cell, both sets: 163 against 143, 30 and 10 | `robust-selfcal/heldout-300.jsonl`, `robust-selfcal/heldout-200.jsonl`, `heldout-selfcal/heldout-200.jsonl` | `default`, `self-calibrated-robust` |
| Joint-state filter held out on seeds 200 to 239, with realistic imperfections: 78 against 78 | `realism/realistic.jsonl`, `selfcal-joint-filter/jsf-realistic-200.jsonl` | `default-realistic`, `joint-state-filter-realistic` |
| Weighted fit on the filter's pixels against the filter alone, seeds 300 to 339 with imperfections: 78 against 64, 19 and 5 | `joint-filter/margin50-300.jsonl`, `selfcal-joint-filter/jsf-selfcal-realistic-300.jsonl` | `joint-state-filter-realistic`, `joint-state-filter-self-calibrated-robust-realistic` |
| The same on seeds 200 to 239: 83 against 78, 14 and 9 | `selfcal-joint-filter/jsf-realistic-200.jsonl`, `selfcal-joint-filter/jsf-selfcal-realistic-200.jsonl` | the same |
| The same without imperfections, seeds 300 to 339: 80 against 66, 17 and 3 | `joint-filter/margin50-300.jsonl`, `selfcal-joint-filter/jsf-selfcal-300.jsonl` | `joint-state-filter`, `joint-state-filter-self-calibrated-robust` |
| Geometric segmentation: 42 against 77, 1 gained, 36 lost | `heldout-selfcal/heldout-200.jsonl`, `geometric-segmentation/geometric-200.jsonl` | `default`, `geometric-segmentation` |
| The same with realistic imperfections: 41 against 78, 0 and 37 | `realism/realistic.jsonl`, `geometric-segmentation/geometric-realistic-200.jsonl` | `default-realistic`, `geometric-segmentation-realistic` |
| Geometric segmentation after self-calibration: 84 against 86, 1 and 3 | `heldout-selfcal/heldout-200.jsonl`, `geometric-segmentation/geometric-selfcal-200.jsonl` | `self-calibrated`, `geometric-segmentation-self-calibrated` |
| Plane-fit segmentation, development seeds 200 to 239: 76 against 77, 1 and 2 | `heldout-selfcal/heldout-200.jsonl`, `segmentation-plane/plane-200.jsonl` | `default`, `geometric-segmentation-plane` |
| The same with realistic imperfections: 75 against 78, 1 and 4 | `realism/realistic.jsonl`, `segmentation-plane/plane-realistic-200.jsonl` | `default-realistic`, `geometric-segmentation-plane-realistic` |
| Plane-fit segmentation, held out on seeds 400 to 439: 74 against 74, 2 and 2 | `segmentation-plane/heldout-400-default.jsonl`, `segmentation-plane/heldout-400-geometric-segmentation-plane.jsonl` | `default`, `geometric-segmentation-plane` |
| The same with realistic imperfections: 80 against 77, 4 and 1 | `segmentation-plane/heldout-400-default-realistic.jsonl`, `segmentation-plane/heldout-400-geometric-segmentation-plane-realistic.jsonl` | `default-realistic`, `geometric-segmentation-plane-realistic` |
| Plane fit, weighted fit and imperfections against labels: 81 against 82, 0 and 1 | `segmentation-plane/heldout-400-self-calibrated-robust-realistic.jsonl`, `segmentation-plane/heldout-400-geometric-segmentation-plane-robust-realistic.jsonl` | `self-calibrated-robust-realistic`, `geometric-segmentation-plane-robust-realistic` |
| The same against the default with imperfections: 81 against 77, 8 and 4; the weighted fit alone, 82 against 77, 9 and 4 | `segmentation-plane/heldout-400-default-realistic.jsonl` and the two files above | `default-realistic`, `geometric-segmentation-plane-robust-realistic`; `default-realistic`, `self-calibrated-robust-realistic` |
| Symmetry completion, development seeds 200 to 239: 82 against 77, 11 and 6; before the rule that the halves meet, 78, 11 and 10 | `heldout-selfcal/heldout-200.jsonl`, `symmetry/dev-200.jsonl` (`symmetry/dev-200-v1.jsonl` before the rule) | `default`, `symmetry-completion` |
| The same on seeds 500 to 539: 79 against 77, 7 and 5; with the 35 N grip against the grip alone, 82 against 81, 7 and 6 | `mustard/confirm-500.jsonl`, `symmetry/confirm-500.jsonl` | `default`, `symmetry-completion`; `grip-force-35`, `symmetry-completion-grip-force-35` |
| No labels, seeds 400 to 439 with imperfections, against labels for the robot and the table: 82 against 81, 2 and 1 | `segmentation-plane/heldout-400-geometric-segmentation-plane-robust-realistic.jsonl`, `no-labels/heldout-400.jsonl` | `geometric-segmentation-plane-robust-realistic`, `no-labels-realistic` |
| The same against labels everywhere: 82 against 82, 2 and 2 | `segmentation-plane/heldout-400-self-calibrated-robust-realistic.jsonl`, `no-labels/heldout-400.jsonl` | `self-calibrated-robust-realistic`, `no-labels-realistic` |
| No labels against the default with imperfections: 82 against 77, 9 and 4; with the 35 N grip, 83, 10 and 4 | `segmentation-plane/heldout-400-default-realistic.jsonl`, `no-labels/heldout-400.jsonl` | `default-realistic`, `no-labels-realistic`; `default-realistic`, `no-labels-grip-force-35-realistic` |
| No labels with and without the 35 N grip: 83 against 82, 2 and 1 | `no-labels/heldout-400.jsonl` | `no-labels-realistic`, `no-labels-grip-force-35-realistic` |
| A held grip force of 35 N per finger, seeds 200 to 239: 82 against 77, 5 and 0 | `heldout-selfcal/heldout-200.jsonl`, `mustard/dev-200.jsonl` | `default`, `grip-force-35` |
| The same on seeds 500 to 539, not run before: 81 against 77, 4 and 0 | `mustard/confirm-500.jsonl` | the same |
| Joint-state robot filter at 5 cm: 66 against 66 and 64 against 64, nothing gained or lost | `joint-filter/baselines-300.jsonl`, `joint-filter/margin50-300.jsonl` (the 4 cm runs are in `margin40-and-baselines-300.jsonl`) | `default`, `joint-state-filter`; `default-realistic`, `joint-state-filter-realistic` |
| Fingers in unknown space inside the decided stack, development seeds 200 to 239: 96 against 89, 8 and 1 | `decided/dev-200.jsonl` | `decided-realistic`, `decided-fingers-in-unknown-realistic` |
| The decided stack against the default on those seeds: 96 against 78, 21 and 3 | `realism/realistic.jsonl`, `decided/dev-200.jsonl` | `default-realistic`, `decided-fingers-in-unknown-realistic` |
| The decided stack held out, seeds 600 to 679 with imperfections: 168 against 137, 38 and 7 | `decided/heldout-600-realistic.jsonl` | `default-realistic`, `decided-realistic` |
| The same in a perfect cell: 162 against 136, 33 and 7 | `decided/heldout-600-perfect.jsonl` | `default`, `decided` |
| Each stack with and without the imperfections: 168 against 162, 13 and 7; 137 against 136, 11 and 10 | both files above | `decided`, `decided-realistic`; `default`, `default-realistic` |
| Regrasping inside the decided stack: 96 against 96, nothing gained or lost | `decided/dev-200.jsonl`, `decided-regrasp/dev-200.jsonl` | `decided-fingers-in-unknown-realistic`, `decided-regrasp-realistic` |
| A cell twice as bad: 74 against 53, 25 and 4; three times: 45 against 29, 23 and 7 | `robustness-curve/scale-2x-600.jsonl`, `robustness-curve/scale-3x-600.jsonl` | `default-realistic-2x`, `decided-realistic-2x`; the same with `3x` |
| Held-out objects, seeds 700 to 739: 41 against 48, 15 and 22 | `heldout-objects/heldout-700.jsonl` | `default-realistic`, `decided-realistic` |
| Low grasps on the held-out objects: 60 against 40, 20 and 0 | `low-grasps/heldout-700.jsonl` | `decided-realistic`, `decided-low-grasps-realistic` |
| Low grasps on the development objects, seeds 200 to 239: 96 against 96, nothing gained or lost | `decided/dev-200.jsonl`, `low-grasps/dev-200.jsonl` | `decided-fingers-in-unknown-realistic`, `decided-low-grasps-realistic` |
| Low grasps in a cell twice as bad, held-out objects: 51 against 38, 14 and 1, with 3 collisions against none | `low-grasps/heldout-objects-2x-700.jsonl` | `decided-realistic-2x`, `decided-low-grasps-realistic-2x` |
| Grip study, held-out objects: 15 N against 35 N, 60 against 40, 20 and 0; against the spring, 60 against 64, 0 and 4 | `grip-study/heldout-objects-700.jsonl` | `decided-realistic`, `decided-grip-force-15-realistic`; `decided-spring-realistic`, `decided-grip-force-15-realistic` |
| Grip study, development objects: 15 N against 35 N, 97 against 96, 2 and 1; against the spring, 97 against 90, 7 and 0 | `grip-study/dev-objects-200.jsonl`, `decided/dev-200.jsonl` | `decided-fingers-in-unknown-realistic`, `decided-grip-force-15-realistic`; `decided-spring-realistic`, `decided-grip-force-15-realistic` |
| Wide grasps, held-out objects: 40 against 40, nothing gained or lost | `grip-study/heldout-objects-700.jsonl`, `stroke-padding/heldout-objects-700.jsonl` | `decided-realistic`, `decided-stroke-padding-realistic` |
| Wide grasps, development objects: 97 against 96, 1 and 0 | `decided/dev-200.jsonl`, `stroke-padding/dev-200.jsonl` | `decided-fingers-in-unknown-realistic`, `decided-stroke-padding-realistic` |
| The decided stack at 15 N against the defaults, held-out objects: 60 against 48, 24 and 12 | `heldout-objects/heldout-700.jsonl`, `grip-study/heldout-objects-700.jsonl` | `default-realistic`, `decided-grip-force-15-realistic` |

The regrasp rerun holds the 22 trials that retried and 4 default records that repeat `eval-sixth.jsonl`, so the tool drops those 4 and reports 88 default trials without a partner; the 69 of 110 is D2's 65 plus the 4 gains. That the other 88 end as in D2's run rests on `regrasp/eval-regrasp.jsonl`, the worker's run of all 110: its 88 trials without a detected failure match D2's records in outcome, candidates, reachable grasps and collision checks, and the later changes touch only what happens after a detected failure. Pooled over both self-calibration sets, the hidden scenes alone gain 10 and lose 1 (p 0.012), while beside gains 13 and loses 7 and open gains 7 and loses 4.

The decided stack's names changed meaning twice. In `decided/dev-200.jsonl` and `heldout-objects/heldout-700.jsonl`, `decided-realistic` is the preset before the fingers loosening, so neither file may be pooled with a later run of that name; the tool refuses records of one trial that disagree. Then the grip study (commit 681a4db) lowered the force from 35 N to 15 N. The names built on the decided stack without a force of their own held 35 N in every file above: `decided`, `decided-realistic`, the two `decided-fingers-in-unknown` names, the two `decided-regrasp` names, `decided-low-grasps-realistic`, the `decided-realistic-2x`, `decided-realistic-3x` and `decided-low-grasps-realistic-2x` cells, and `decided-stroke-padding-realistic`, run at 09fe60d. Each now has a twin ending in `-grip-force-35`, such as `decided-realistic-grip-force-35`, that replays those records. The names that set a force, such as `decided-spring-realistic` and `decided-grip-force-15-realistic`, kept their meaning; the latter is today's `decided-realistic`. Each record now carries a digest of its configuration, and `--resume` stops rather than finish a run whose file holds one of its trials under another configuration or none. The robustness curve's first two rows are seeds 600 to 639 of the held-out files, counted from records filtered to those seeds, since the tool has no seed filter. The spring rerun of the held-out objects (`heldout-objects/spring-grip-700.jsonl`) holds only the 74 trials that reached closing. Its variant name, `decided-realistic-spring-grip`, is registered by `heldout-objects/spring.py`, not by the runner: it is the preset before the loosening with the hand's spring, which `decided-spring-realistic` is not, since that one has the loosening. Its 65 of 120 counts the other 46 as failures, as they were with 35 N.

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

MuJoCo packages | https://pypi.org/pypi/mujoco/json and https://pypi.org/pypi/mujoco-core/json
- mujoco 4.2.0, first file uploaded 2026-12-16, license "Apache-2.0", requires "mujoco-core==4.2.0"
- mujoco-core 4.2.0 wheels include "mujoco_core-4.2.0-cp313-cp313-win_amd64.whl" and "mujoco_core-4.2.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"

Other packages | https://pypi.org/pypi/<name>/json
- octomap-python 1.10.0.0, license "BSD-3-Clause", Windows wheels for cp310 to cp314
- ompl 2.0.3, license "BSD-3-Clause", no Windows wheel
- coacd 1.0.14, license "MIT", Windows wheel present
- pybullet 3.2.7, uploaded 2025-01-30, wheels for cp36 to cp311 only

Menagerie Panda | https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda/LICENSE
- "Apache License" / "Version 2.0, January 2004"

Franka Hand product manual R50010 1.2 | https://franka.de/hubfs/Product%20Manual%20Franka%20Hand_R50010_1.2_EN.pdf
- Section 5.1, Mechanical Data: "Grasping (continuous) force adjustable [N] 30-70", "Travel Range [mm] 80", "Travel Speed (per finger) [mm/s] 50"

YCB object set, Calli et al., IJRR 2017 | https://www.eng.yale.edu/grablab/pubs/Calli_IJRR2017.pdf
- Table 1, "The objects scanned in the Yale-CMU-Berkeley object and model set": object 6, "Mustard bottle", mass 603 (grams); its Rubik's cube row reads 252, and its tennis ball 3.6

YCB benchmarking paper, Calli et al., IEEE Robotics & Automation Magazine 22(3), 2015 | https://www.eng.yale.edu/grablab/pubs/Calli_RAM2015.pdf
- Table 2, "Object set items and properties", masses in grams: "Cracker box 411", "Mustard bottle 603", "Gelatin box 97", "Banana 66", "Foam brick 28", "Large marker 15.8", "Rubik's Cube 94"
- Its arXiv preprint (https://arxiv.org/abs/1502.03143), Table II, gives some objects other masses (the mustard bottle 431 g, the large marker 16 g) and has no Rubik's cube

Menagerie Panda finger actuator | https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/franka_emika_panda/panda.xml
- `<fixed name="split">` with `finger_joint1` and `finger_joint2`, each at `coef="0.5"`
- `<general class="panda" name="actuator8" tendon="split" forcerange="-100 100" ctrlrange="0 255" gainprm="0.01568627451 0 0" biasprm="0 -100 -10"/>`
- Scaled by 10 in `sim/scene.py`, the closed hand pulls the tendon with 1000 N per meter of its length, which is half the opening, and each finger takes half: 250 N per meter of opening.

The sampler coverage numbers in D3 and the run results in D4 come from the reviewers' scripts in this session and a checker's reruns, not from a published source.
