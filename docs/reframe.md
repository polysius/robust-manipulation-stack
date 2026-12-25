# Reframe: robust manipulation stack

I searched Documents (Projects, School, Career, cs), the names of your 24 GitHub repos and WSL, and found no code for this, so this works from your one sentence.

## Which problem is this?

| Reading | Term that names it | Sign that tells it apart |
|---|---|---|
| A. Perception-to-grasp pick-and-place pipeline | sense-plan-act pipeline | The map is thresholded to free/occupied before the planner sees it, and each module hands the next one best estimate. |
| B. Planning under uncertainty | chance-constrained or belief-space planning | The planner reads probabilities (voxel occupancy, pose covariance) and returns a risk number with each path. |
| C. Multi-modal manipulation planning | stratified configuration space | "Stratified" means contact modes (free motion, grasping, carrying), and the planner searches over mode switches. |

I picked **A**. A PCA grasp and a standard PRM each pass a single estimate forward, and nothing in the sentence says the map's probabilities reach the planner. "Stratified" next to "PRM" most likely names the sampler. I found no algorithm published as "stratified PRM", but Geraerts and Overmars benchmarked that idea inside a PRM under the name "cell-based" sampling. The top terms below are the ones that move you from A toward B, which is what "under environmental uncertainty" promises.

One wording trap: the "probabilistic" in probabilistic roadmap refers to random sampling, not to an uncertain world. As written, only the mapping clause handles uncertainty.

## Terms, ranked by how much they change the build

**1. Chance constraint.** A bound on the probability that the plan violates a constraint (here, a collision), in place of requiring certainty.
- Names: "robust ... under environmental uncertainty."
- Used by: Luders, Kothari and How, [Chance Constrained RRT for Probabilistic Robustness to Environmental Uncertainty](https://dspace.mit.edu/entities/publication/024445f3-870e-40cb-90ce-747c13bfe633), which "uses chance constraints to guarantee probabilistic feasibility for linear systems."
- Ask for: "Give each roadmap edge a collision probability from the voxels it sweeps (assuming independent voxels, one minus the product of their free probabilities), and return the cheapest path whose total risk stays under a bound." This is what turns the map's probabilities into planning decisions. Two cautions: the independence assumption makes the number depend on voxel size, and unknown voxels at 0.5 push it toward 1, so settle the unknown-space policy first.

**2. Log-odds occupancy with clamping.** Each voxel stores the log-odds that it is occupied, sensor hits and misses add fixed increments, and clamping caps the value so the map can still change when objects move.
- Names: "probabilistic mapping."
- Used by: [OctoMap](https://octomap.github.io/): "Modeling and updating is done in a probabilistic fashion," and "Unknown areas of the environment are implicitly encoded in the map." Its [API](https://octomap.github.io/octomap/doc/classoctomap_1_1AbstractOccupancyOcTree.html) sets hit and miss probabilities that "will be converted to logodds" and "the maximum threshold for occupancy clamping."
- Ask for: "Build the map as an OctoMap, expose the hit, miss and clamping parameters, and hand the planner each voxel's occupancy probability plus an unknown flag, not a map thresholded at 0.5."

**3. Analytic vs data-driven grasp synthesis.** Analytic methods "construct force-closure grasps" by optimizing stability criteria over a hand and object model. Data-driven methods "rely on sampling grasp candidates for an object and ranking them according to a specific metric," using experience that "can be a heuristic or is generated in simulation or on a real robot."
- Names: "PCA-based grasp synthesis." A principal axis is a heuristic, so by this split your method belongs on the data-driven side, but only once it samples and ranks. A single PCA grasp does neither.
- Used by: Bohg et al., [Data-Driven Grasp Synthesis: A Survey](https://arxiv.org/abs/1309.2660), the source of both definitions above.
- Ask for: "Use the PCA frame as a heuristic candidate generator: vary approach axis, depth and roll around it, then score and rank."

**4. Robust grasp quality (built on force closure).** The probability that a grasp still holds when object pose, gripper pose and friction are perturbed. Force closure is the test underneath: GPD defines a force-closure grasp as one where "the contact wrenches (i.e. the forces and torques that can be exerted by the contacts) span the origin."
- Names: "robust" and "grasp synthesis under environmental uncertainty."
- Used by: [Dex-Net 1.0](https://berkeleyautomation.github.io/dex-net/): "Each grasp includes an estimate of the probability of force closure under uncertainty in object and gripper pose and friction." The Bohg survey reports real-robot studies concluding "that the classic metrics are not good predictors for grasp success in the real world," which is the gap perturbation-based scores aim at.
- Ask for: "Score each candidate by Monte Carlo: sample pose and friction noise, check force closure each time, and rank by the success fraction."

**5. Generator and IK stages.** Treat pick-and-place as a chain of stages in which a grasp generator's outputs must pass inverse kinematics and collision checks before any motion is planned.
- Names: "software stack," specifically the join between "grasp synthesis" and "motion planning."
- Used by: [MoveIt Task Constructor](https://moveit.picknik.ai/main/doc/tutorials/pick_and_place_with_moveit_task_constructor/pick_and_place_with_moveit_task_constructor.html), which plans "tasks that consist of multiple different subtasks (known as stages)." A generator stage produces grasp poses, and a `ComputeIK` stage wraps it to solve inverse kinematics for each one.
- Ask for: "Filter ranked grasps by IK reachability and pre-grasp collision before calling the PRM, and fall back to the next grasp when planning fails."

**6. Belief space.** Planning over probability distributions of the state in place of single states.
- Names: "under environmental uncertainty," when the uncertain thing is the robot's or the object's pose rather than the obstacles.
- Used by: Prentice and Roy, [The Belief Roadmap](https://dspace.mit.edu/handle/1721.1/58752), "a belief-space variant of the Probabilistic Roadmap algorithm," efficient "for linear Gaussian systems."
- Ask for: "Propagate pose covariance along roadmap edges and prefer paths that end with low uncertainty at the pre-grasp pose." For a fixed-base arm with good encoders this is usually more than you need. It matters on a mobile base or when object pose estimates are poor.

**7. Local reference frames for grasp candidates.** Run the eigen-decomposition on surface normals in a small neighborhood of each sampled point, not on the whole object, then place 6-DOF hand poses in those frames.
- Names: "PCA-based."
- Used by: ten Pas et al., [Grasp Pose Detection in Point Clouds](https://arxiv.org/abs/1706.09911), which computes "a local reference frame at p by evaluating the Eigenvectors of the matrix M(p)" (a sum of normal outer products in a ball around p) and samples "several thousand" candidates where "each candidate is a 6-DOF hand pose."
- Ask for: "Replace whole-object PCA with GPD-style local frames so grasps work on non-convex and partially seen objects."

**8. Cell-based (stratified) sampling, measured by dispersion.** Split the space into cells and draw one sample per cell so coverage is even. Dispersion, the largest empty gap between samples, measures how well they cover.
- Names: "stratified PRM."
- Used by: Geraerts and Overmars, [Sampling Techniques for Probabilistic Roadmap Planners](https://webspace.science.uu.nl/~gerae101/pdf/sampling.pdf): "we take random configurations within cells of decreasing size in the workspace," which "should lead to a much better spread of the samples." On their rooms scene "the cell-based approach seemed to have the lowest variance," but no single sampler was fastest across their scenes, and they tested free-flying 6-DOF bodies, not arms. LaValle's [low-discrepancy sampling](https://lavalle.pl/planning/node210.html) says Halton points give "discrepancy (and dispersion)" lower "than that for random samples," but warns that the dispersion constant "increases exponentially" with dimension, which matters for a 7-joint arm.
- Ask for: "Benchmark uniform, cell-based and Halton samplers on our scenes, reporting time to solve and run-to-run variance." In writing, say "cell-based" or "stratified sampling," because "stratified PRM" can be misread as reading C.

**9. Narrow passage.** A thin region of free configuration space that uniform samples rarely hit, such as the gripper sliding between clutter to reach the object.
- Names: what "stratified" sampling does not fix. Even coverage still rarely lands in a thin region near the grasp.
- Used by: [OMPL's state samplers](https://ompl.kavrakilab.org/samplers.html): "samples near obstacles improve the chance of finding samples in narrow passages." Geraerts and Overmars test seven samplers built for "the so-called narrow passage problem."
- Ask for: "Add Gaussian or obstacle-based samples around the pre-grasp region and measure success in cluttered scenes."

**10. Lazy collision checking.** Build the roadmap without checking edges, and check only the edges on a candidate path.
- Names: keeping the "PRM" valid while "probabilistic mapping" keeps changing the map.
- Used by: OMPL's [LazyPRM](https://ompl.kavrakilab.org/classompl_1_1geometric_1_1LazyPRM.html): "the planner uses lazy collision checking."
- Ask for: "Keep one roadmap across map updates, reset each edge's cached validity when the map changes, and recheck only the edges a query uses."

**11. Stratified configuration space.** A configuration space made of lower-dimensional pieces (strata) joined together. In Goodwine and Burdick's examples, legged robots and finger repositioning, the pieces correspond to which feet or fingers are touching.
- Names: the other reading of "stratified."
- Used by: Goodwine and Burdick, [motion planning for kinematic stratified systems](https://authors.library.caltech.edu/records/mrvxc-6gg91): "robotic systems with a 'stratified' configuration space," which "include quasi-static legged robots and kinematic models of object manipulation by finger repositioning."
- Ask for: "Model pick-and-place as transit, grasp and transfer modes and plan across the mode switches." Ask for this only if that is what you are building. Otherwise write "stratified sampling," never "stratified" alone.

## Neighboring fields

**Mobile robot navigation costmaps.** Nav2's [inflation layer](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/inflation/) "places an exponential decay functions around obstacles to increase cost to traverse near collision" and "a lethal cost around obstacles within the robot's fully inscribed radius." It makes the unknown-space choice a named switch: `inflate_unknown`, "Whether to inflate unknown cells as if lethal."
- Carries over: soft cost near obstacles in place of a binary free/occupied test, and an explicit, configurable policy for unknown cells.
- Breaks: for a round base the 2D grid is the configuration space, so inflating obstacles by the robot's radius lets the planner treat the robot as a point. An arm's configuration space has 6 or 7 dimensions, and workspace inflation only gives clearance per link per configuration.
- Terms back: inflation radius, inscribed radius, lethal cost, unknown-as-lethal.

**Monte Carlo rendering.** PBRT's [stratified sampler](https://pbr-book.org/3ed-2018/Sampling_and_Reconstruction/Stratified_Sampling) divides the domain into "strata" and "places each sample at a random point inside each stratum by jittering the center point."
- Carries over: jittered strata, and low-discrepancy sequences such as Halton and Sobol. LaValle calls Halton points "a reasonable deterministic replacement for random samples."
- Breaks: rendering wants a low-variance estimate of an integral. A roadmap wants connectivity, and the region that matters is the narrow one, which even strata don't target. Strata also multiply with dimension: halving each axis of a 7-joint space gives 128 cells at the first split and 16,384 at the second. Geraerts and Overmars split the 3D workspace, not the full configuration space. LaValle [relates the two measures](https://lavalle.pl/planning/node209.html): "low-discrepancy implies low-dispersion," but "lower dispersion can usually be obtained by ignoring discrepancy." A roadmap only needs the dispersion half.
- Terms back: jittered sampling, discrepancy vs dispersion, Halton, Sobol.

**Collision-detection geometry.** OBBTree ([Gottschalk, Lin and Manocha](https://techreports.cs.unc.edu/papers/96-013.pdf)) fits boxes by PCA: "Two of the three eigenvectors of the covariance matrix are the axes of maximum and of minimum variance, so they will tend to align the box with the geometry of a tube or a flat surface patch."
- Carries over: your PCA step is OBB fitting. OBBTree improved on raw vertex covariance, noting that "a number of vertices of the triangle lie in the interior," by using the convex hull and integrating over its surface. The point-cloud equivalent is to make density uniform, for example by voxel downsampling, before PCA.
- Breaks: OBBTree has the whole mesh. A single depth view has only the camera-facing side, so the minimum-variance axis can point along the view direction rather than across the object's thin side. A tight box also says nothing about friction or finger fit.
- Terms back: oriented bounding box, convex-hull covariance, box-based grasp generation (Huebner et al., [Grasping Known Objects with Humanoid Robots: A Box-Based Approach](https://h2t.iar.kit.edu/pdf/Huebner2009.pdf)).

## What you didn't mention

- **Unknown-space policy.** OctoMap keeps unknown space, so the planner has to treat it as free (fast, risky) or occupied (safe, and able to block every path). This one choice changes which paths exist at all.
- **Segmentation and calibration.** PCA is only as good as the object segment (table-plane removal, clustering), and hand-eye calibration error moves every grasp the same wrong way: a translation error by a fixed offset, a rotation error by an amount that grows with distance from the camera. In practice both are environmental uncertainty.
- **Closed-loop execution.** Re-sense after the approach, detect a failed grasp from gripper width or force, then regrasp and replan.
- **Evaluation protocol.** "Robust" needs a number: success rate over N randomized scenes, against a baseline (uniform PRM, centroid grasp), with one ablation per module. The [YCB object set](https://arxiv.org/abs/1502.03143) exists "to facilitate benchmarking in robotic manipulation" with "example task protocols." In simulation, randomize object pose, clutter and sensor noise per trial. [Domain randomization](https://arxiv.org/abs/1703.06907) names that idea, "randomizing rendering in the simulator," though it was introduced for training models that transfer to the real world, not for testing.
- **"Robust" vs "probabilistic."** In planning and control, "robust" usually means a guarantee over a bounded set of disturbances. Chance constraints (term 1) and Dex-Net's robust grasp quality (term 4) are guarantees in probability. If you build those, "probabilistic robustness," the CC-RRT title's phrase, is the accurate wording.

## Your description, rewritten

**Sayable now.** Only your three modules, in the field's words:

> A sense-plan-act manipulation stack built for environmental uncertainty: a probabilistic occupancy map, a PRM motion planner with stratified (cell-based) sampling, and grasps aligned to the object's principal axes.

**Target spec (reading A).** What to build to earn "robust"; brackets mark choices you still have to make:

> A perception-to-grasp manipulation pipeline for [partially observed tabletop] scenes. A probabilistic occupancy map (log-odds voxels with clamping, unknown space treated as [occupied]) feeds a PRM planner with cell-based stratified sampling [and obstacle-biased samples near the pre-grasp]. Grasp candidates are sampled around the principal axes of the segmented object cloud, ranked by robustness of force closure to pose noise, and filtered for IK reachability before planning. Evaluated on [N] randomized scenes [with YCB objects], reporting grasp and plan success against [uniform-sampling PRM, centroid-grasp] baselines.

If the planner uses the map's probabilities (B):

> ...a chance-constrained PRM whose edges carry collision probability from the occupancy map, returning paths whose total collision risk stays below [bound]...

If "stratified" means contact modes (C):

> ...a multi-modal planner over a stratified configuration space (transit, grasp, transfer)...
