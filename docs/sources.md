# Confirmed sources (URL that loaded + verbatim quote obtained by opening it)

CC-RRT | https://dspace.mit.edu/entities/publication/024445f3-870e-40cb-90ce-747c13bfe633
- Title: "Chance Constrained RRT for Probabilistic Robustness to Environmental Uncertainty"
- "uses chance constraints to guarantee probabilistic feasibility for linear systems"
- "For motion planning problems involving many or unbounded forms of uncertainty"

Belief Roadmap | https://dspace.mit.edu/handle/1721.1/58752
- "planning in belief space can be done efficiently for linear Gaussian systems"
- "by using a factored form of the covariance matrix"
- "a belief-space variant of the Probabilistic Roadmap algorithm called the Belief Roadmap (BRM)"

OctoMap home | https://octomap.github.io/
- "Modeling and updating is done in a _probabilistic_ fashion."
- "Unknown areas of the environment are implicitly encoded in the map."

OctoMap API | https://octomap.github.io/octomap/doc/classoctomap_1_1AbstractOccupancyOcTree.html
- "sets the maximum threshold for occupancy clamping (sensor model)"
- "sets the probability for a "hit" (will be converted to logodds) - sensor model"
- "sets the probability for a "miss" (will be converted to logodds) - sensor model"

LaValle low-discrepancy | https://lavalle.pl/planning/node210.html
- "The resulting discrepancy (and dispersion) is lower than that for random samples (with high probability)."
- "The result is a reasonable deterministic replacement for random samples in many applications."
- "The most famous and widely used (t,s)-sequences are Sobol' and Faure"

Geraerts & Overmars | https://webspace.science.uu.nl/~gerae101/pdf/sampling.pdf  (read from rendered PDF pages)
- "In Section 4 we consider seven non-uniform sampling techniques that have been designed to deal with the so-called narrow passage problem."
- "cell-based In this approach we take random configurations within cells of decreasing size in the workspace. The first sample is generated randomly in the whole space. Next we split the workspace in 2^3 equally sized cells. In a random order we generate a configuration in each cell. ... This should lead to a much better spread of the samples over the configuration space."
- "But for each scene another technique was the fastest. There was just one exception."
- "The cell-based approach seemed to have the lowest variance."
- "In this study we restricted ourselves to free-flying objects in a three-dimensional workspace. Such objects have six degrees of freedom"
- Halton: "Halton point sets have been used in discrepancy theory to obtain a coverage of a region that is better than using a grid"

OMPL samplers | https://ompl.kavrakilab.org/samplers.html
- "The idea is that samples near obstacles improve the chance of finding samples in narrow passages."
- Gaussian sampler sentence present.

OMPL LazyPRM | https://ompl.kavrakilab.org/classompl_1_1geometric_1_1LazyPRM.html
- "The difference is that the planner uses lazy collision checking."
- "LazyPRM is a planner that constructs a roadmap of milestones that approximate the connectivity of the state space, just like PRM does."

Goodwine & Burdick | https://authors.library.caltech.edu/records/mrvxc-6gg91
- "We present a general motion planning algorithm for robotic systems with a "stratified" configuration space."
- "Such systems include quasi-static legged robots and kinematic models of object manipulation by finger repositioning."

"stratified PRM" search: no named algorithm found in two web searches.

Nav2 inflation | https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/inflation/  (read in a real browser)
- "This layer places an exponential decay functions around obstacles to increase cost to traverse near collision. It also places a lethal cost around obstacles within the robot's fully inscribed radius - even if a robot is non-circular for optimized first-order collision checking."
- "<inflation layer>.inflate_unknown Type: bool Default: false Whether to inflate unknown cells as if lethal."

PBRT stratified | https://pbr-book.org/3ed-2018/Sampling_and_Reconstruction/Stratified_Sampling
- "These regions are commonly called strata, and this sampler is called the StratifiedSampler."
- "The stratified sampler places each sample at a random point inside each stratum by jittering the center point of the stratum..."

Bohg survey | https://arxiv.org/abs/1309.2660
- "We review the work on data-driven grasp synthesis and the methodologies for sampling and ranking candidate grasps."
- "We also draw a parallel to the classical approaches that rely on analytic formulations."

Dex-Net | https://berkeleyautomation.github.io/dex-net/  (Dex-Net 1.0 section)
- "Each grasp includes an estimate of the probability of force closure under uncertainty in object and gripper pose and friction"

GPD | https://arxiv.org/abs/1706.09911  (PDF read as images)
- "We use the traditional notion of force closure. A contact configuration is a force closure grasp when the contact wrenches (i.e. the forces and torques that can be exerted by the contacts) span the origin."
- "Step 3 samples N (several thousand) grasp candidates from the ROI where each candidate is a 6-DOF hand pose."
- "for each sampled point, we calculate a local reference frame at p by evaluating the Eigenvectors of the matrix M(p) = sum_{q in C ∩ B_r(p)} n(q) n(q)^T, where n(p) denotes the outward pointing unit surface normal at p"

Huebner et al. 2009 | https://h2t.iar.kit.edu/pdf/Huebner2009.pdf  ("Grasping Known Objects with Humanoid Robots: A Box-Based Approach")
- "comprising an off-line, box-based grasp generation technique on 3D shape representations."

MoveIt Task Constructor | https://moveit.picknik.ai/main/doc/tutorials/pick_and_place_with_moveit_task_constructor/pick_and_place_with_moveit_task_constructor.html
- "MoveIt Task Constructor provides a way to plan for tasks that consist of multiple different subtasks (known as stages)."
- "Now, create a stage to generate the grasp pose." / "This is a generator stage, so it computes its results without regard to the stages before and after it."
- "Now, we create the `ComputeIK` stage"

YCB | https://arxiv.org/abs/1502.03143  (PDF read as image)
- "The Yale-CMU-Berkeley (YCB) Object and Model set, intended to be used to facilitate benchmarking in robotic manipulation"
- "we provide a framework and a number of example task protocols along with experimental implementation of them."

OBBTree | https://techreports.cs.unc.edu/papers/96-013.pdf  (UNC TR96-013, read as images)
- "Two of the three eigenvectors of the covariance matrix are the axes of maximum and of minimum variance, so they will tend to align the box with the geometry of a tube or a flat surface patch."
- "Using the covariance matrix of the triangle vertices is a simple way to compute a tight fitting OBB. In many models, a number of vertices of the triangle lie in the interior. We improve the algorithm by using the convex hull of the vertices of the triangles."
- "One can sample the convex hull 'infinitely densely' by integrating over the surface of each triangle"

Domain randomization | https://arxiv.org/abs/1703.06907
- "This paper explores domain randomization, a simple technique for training models on simulated images that transfer to real images by randomizing rendering in the simulator."

ADDED AFTER FIRST CHECK
Bohg survey PDF p.1-2 | https://arxiv.org/abs/1309.2660 (PDF read as images)
- "Following Shimoga [2], analytic refers to methods that construct force-closure grasps with a multi-fingered robotic hand that are dexterous, in equilibrium, stable and exhibit a certain dynamic behaviour. Grasp synthesis is then usually formulated as a constrained optimization problem over criteria that measure one or several of these four properties."
- "Empirical or data-driven approaches rely on sampling grasp candidates for an object and ranking them according to a specific metric. This process is usually based on some existing grasp experience that can be a heuristic or is generated in simulation or on a real robot."
- "Only recently, several articles [39, 40, 24] have analyzed this question and came to the conclusion that the classic metrics are not good predictors for grasp success in the real world."

LaValle node209 | https://lavalle.pl/planning/node209.html (browser innerText)
- "For example, for any , (5.23) which means low-discrepancy implies low-dispersion. Note that the converse is not true."
- "Even though low-discrepancy implies low-dispersion, lower dispersion can usually be obtained by ignoring discrepancy"

LaValle node210 context (browser innerText): the "lower than that for random samples" sentence follows the Halton sequence description; later: "They both achieve asymptotically optimal discrepancy; however, the constant in their asymptotic analysis increases more than exponentially with dimension [738]. The constant for the dispersion also increases exponentially" (refers to Halton/Hammersley).

MoveIt (browser innerText): "Now, we create the ComputeIK stage, and give it the name generate pose IK as well as the generate grasp pose stage defined above." / code: "std::make_unique<mtc::stages::ComputeIK>("grasp pose IK", std::move(stage))" / "Some robots have multiple inverse kinematics solutions for a given pose"

Browser re-check confirmed verbatim on live pages: OctoMap home (both quotes), LaValle node210 (all), OMPL samplers, OMPL LazyPRM, PBRT (both), MoveIt stages sentence.

CUT (could not confirm): Leven & Hutchinson / Kallmann & Mataric dynamic roadmaps; bridge test (Hsu et al.); LaValle-Branicky-Lindemann 2004 PDF; Huebner & Kragic IROS 2008.
