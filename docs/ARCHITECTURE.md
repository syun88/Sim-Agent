# Language tasks and selectable robots in Genesis

The native viewer owns the only live simulation. FastAPI is a command, progress, and result broker;
it does not instantiate an environment. The same `TaskExecutor` is used by the native owner,
headless verification scripts, and the asynchronous execution wrapper.

The [Japanese README](../README.md#アーキテクチャーと処理の流れ) describes the end-to-end
runtime, provider selection, task compilation, executable skills and their storage. This document
adds implementation details. The normal broker does not construct the asynchronous wrapper.

## Observed state and perception boundary

`agent/world_state.py` builds state from known Genesis entities. Positions, orientations,
velocities, collision bounds and contacts are measured from the live simulation. Object IDs are
registered by scene setup; colour currently comes from the ID and type from known names, not
image classification. `agent/scene_relations.py` combines contacts and bounds for support
relations. Hand occupancy is derived from `pinch_established`, with one object ID per hand;
an ambiguous multiple-object pinch is not represented as a group hold.

The normal Ollama request contains text and state JSON, with no image payload, including when
the configured model is named `qwen3-vl:4b`. Unknown-object detection, RGB/depth pose estimation,
occlusion tracking and arbitrary object discovery are not connected to this runtime. Mesh-based
gripper discovery is geometric analysis of supplied robot assets, not VLM visual perception.
Random layout planning reads the measured positions after reset rather than remembered defaults.

## Language and grounding

`planning/agent_planner.py` asks a configured provider for typed meaning/proposals, not motor commands.
Unfamiliar language first uses a compact `InstructionMeaning` context without action recipes:
desired final predicates, a request for ordered actions, or an unsupported task. Ordered
interpretations then use `ActionProposal`, with a declared actions/error `mode` and one action `items` array.
Validated meaning/proposals become the compiler-facing `TaskProgram`. Literal end-holder
bindings are checked independently by `planning/goal_language.py`; corrections of model
ownership bias are recorded in `planning_evidence.semantic_binding_repairs`.
The bounded Pydantic schema in `planning/task_program.py` has eleven operations: pick, handover,
place, approach, move, open, close, home, throw, pour, joint. Each action can name an object, acting arm, receiving
arm, semantic destination, or a 1–30cm relative motion. Extra fields and arbitrary code are rejected.
There are at most 24 intentions and 144 compiled skills.

The provider sees current object positions, the contact-derived occupancy of both hands, and a
compact discourse context. The compiler resolves `it`, held:left/right, and spatial references
against this snapshot. It simulates occupancy over the complete program before execution.
A second pick by another hand becomes a handover. A place automatically acquires an unheld
object, while an already held object is transported without opening the gripper again.

A hand cannot hold two objects or receive an object while occupied. A low-level lift must follow
a grasp, a release must name the held object, and transport requires a hold. Unsupported objects
and targets, invalid distances, and unresolved references fail before motion.

Japanese/English clauses covered by `planning/language_fallback.py` provide an explicit fallback.
When the entire request has an exact parse, the model cannot silently change its ordered object,
arm, receiver, or destination trace. Invalid provider programs receive one bounded repair attempt.
Provider failures contain categories rather than exception strings that could reveal credentials.
Free paraphrases require a functioning language model; the fallback does not guess the first task.
The native entry point defaults `OPENARM_FAST_LANGUAGE` to `1` after loading
`.env`. When the entire instruction already compiles against the observed world,
it returns that exact program immediately as `deterministic_fallback`, with no
model name or round trip. Unrecognised wording still uses the model. Setting this
flag to `0` retains model confirmation for multi-action exact requests; the same
signature/quantity/object checks apply. This cuts avoidable planning latency,
independently of the native physics/motion speed improvements below.

Object-relative placement retains both a reference object and a typed relation (`on`, `left_of`,
`right_of`, `front_of`, `behind`, `near`), rather than reducing a noun phrase to a table region.
`references.py` and `spatial_language.py` identify literal support/anchor and preservation phrases
independently of model generation. The provider receives these source constraints and the full
JSON schema in its prompt as well as its structured-output decoder. The final intentions must
preserve each anchor/relation and cannot manipulate a noun that is only a reference or explicitly
left in place. Negated actions are constraints, not affirmative clauses. One rejected model
program can be repaired; a fully understood deterministic alternative is explicitly labelled.
There is no single multi-action few-shot example to copy into an unrelated instruction.

`skills/spatial_placement.py` uses observed Genesis collision bounds for placement height and
separation. A stack releases the held cube above the support's top surface. Verification requires
actual support contact, at least 65% horizontal support overlap, a support gap below 4mm,
horizontal alignment within 12mm, upright attitude, stable speed and no finger hold. The support
must remain undisturbed. IK success alone never establishes a stack.

## Goal search and observed execution

An unordered final-state request can instead specify up to twelve `TaskGoal` predicates:
holding, table placement or relative placement, plus `keep_in_place` constraints. Actions,
goals and an error are mutually exclusive in `TaskProgram`. Procedural instructions retain
their explicit sequence and hands; the goal path does not replace them with a final-state shortcut.

`planning/goal_search.py` searches known pick/handover/place/empty-arm preparation effects,
with a 4,000-state and 24-action budget. It models occupied hands, elevated holds versus table
pinches, support clearance, table buffers and measured empty-arm preparation. Objects that are
not goal subjects remain protected at their original positions. Source geometry and spawn-admitted arms
inform costs and buffer overlap checks, not a claim of certified physical executability.

`execution/goal_executor.py` executes one semantic action, reobserves Genesis and searches the
remaining goals. Look-ahead grasp offsets from the complete suffix are retained. The helper
`park_empty_arm` rises, changes posture above table objects and descends to a private-FK home
frame; it monitors object disturbance and the other hand's real hold. Preparation evidence is
bound to the measured hand pose. `observe_scene` independently verifies final predicates with
the existing physical goal checker. No object state is prescribed by symbolic transitions.

Only a stable, contact-free table pick failure is eligible for at most two search repairs.
Failed transitions remain blocked even if an empty arm is merely parked; partial exchanges
and loaded failures stop. The result retains failed attempts, all requested final predicates
and original preservation positions. Frame permission for another requested goal object does
not waive its physical hold or any explicit protection condition. See
[design, research context and reproducible cases](GOAL_PLANNING.md).

## Executable skills, experience and limits

`models/schemas.py` defines seventeen `PlanStep` skill names. `skills/robot_skills.py` dispatches
the executable Python implementations, with `skills/dynamic_skills.py`, `skills/pouring.py` and
`skills/spatial_placement.py` supplying specialised operations. `robots/executor.py` adapts the
controller and skills to imported robot geometry while sharing `TaskExecutor`'s execution loop.
These files are version-controlled code; no runtime `SKILL.md` loader synthesises a new action.
New sentences can compose existing operations without a sentence-specific implementation.
A new physical operation still needs a representation, controller, capabilities, preconditions
and measured postconditions. The planner does not synthesise arbitrary robot code.

Imported robot bundles in gitignored `outputs/robots/<id>/` contain generated geometry, IK and
scene settings. `robots/skill_recipes.py` can also save `handover_skills.json` after a physically
verified exchange. It stores configuration-bound geometric parameters and initial IK candidates,
not executable code or recorded motor playback. Reuse recomputes and validates the current path.

`TaskExecutor.discourse` is a short reference context, cleared on reset; it does not prove a hold.
`memory/graph_memory.py` implements Neo4j/local history storage, but the normal native caller
passes the current task's reference/preparation decisions to `planner.plan` as context.
It neither retrieves Neo4j history for this call nor automatically saves
`/api/genesis/result` through `MemoryStore.save_execution`.
The broker's task records are held in `app.state.executions` until server restart. Standalone
verification scripts separately export JSON evidence. A connected Neo4j status does not imply
experience retrieval or automatic learning in the native planning loop.

Each action and hand currently refer to one object. Stacking two cubes is implemented; jointly
grasping and handing over that stack is not. The support-relation helper does not supply group
grasp/transport semantics. Rubbing, arbitrary contact tasks and new physical skill synthesis
remain unimplemented. The bounded task supervisor described below chooses existing recovery
tools; it does not generate a new contact controller. No fine tuning, VLA or learned
world model is used by this implementation.

## URDF registration, scene selection and reachable setup

The built-in default is the attached official OpenArm v2. `/api/robots/import` inspects a local
URDF folder without constructing Genesis. `robots/registry.py` resolves mesh references in a
generated URDF, retains source joint types/limits/effort/velocity, selects up to two longest distinct
actuated leaf chains, and saves all candidate chains and warnings. The original files are unchanged.
Generated local bundles live in gitignored `outputs/robots/<id>/`. The source hash is checked
before loading an existing profile. Continuous joints retain unbounded angular limits.

`robots/urdf.py` evaluates the URDF tree, spatial Jacobians and bounded private IK. The generated
`solve_ik.py` exports an IK solution without moving the live scene. This is kinematic evidence;
`scripts/verify_imported_robot.py` separately compares FK against Genesis and drives actual motors.
URDF masses are preserved. Optional `actuators.json` explicitly replaces export placeholder
effort/velocity limits using named hardware presets; no hardware is inferred from mesh names.
The STS3215-C001 7.4V preset records 1.9123Nm peak torque, 5.454rad/s no-load speed and
0.4903Nm rated torque, with the FEETECH specification URL. Source URDF bytes remain unchanged.
The metadata enters the asset/configuration hash and invalidates previous runtime evidence.
Adjacent parent/child collision geometry supplies connected IK intervals; normal candidate,
edge and curve checks still run. The analytic orientation-residual Jacobian is checked against
finite differences, including near-180-degree rotations.

`POST /api/robots/select` queues a command for the existing native owner. It closes the previous
world, creates the selected robot's world and executor, then persists the successful selection.
A held object must first be released or reset. On load failure the owner reconstructs its previous
profile. Only one world/viewer is live. `GenericURDFEnvironment` creates a ground plane, desk and
selected fixed-base URDF, without the OpenArm Cell or any OpenArm robot entity.

`robots/spawn.py` projects each chain's initial tool position onto the desk for the default layout.
Random layouts instead clip a chain-length reach bound against the desk and use jittered strata
across that rectangle. The candidates must still pass full geometry and IK admission, including
connected adjacent-link joint intervals; the reach bound itself is not a clearance certificate.
Admission checks full-pose IK at the settled cube center and at 4cm and 8cm
above it, including robot/desk collision clearance. Detected jaws also require five closure samples
with aperture-centering compensation and a 3cm verification-lift pose. The live approach separately
checks the full 49-sample closure and its interpolation; admission alone is not physical evidence.
`spawn_validation.json` records the actual solutions and residuals. Random resets sample
new candidates and repeat the checks; explicit unreachable or colliding coordinates fail. Cubes
must also be clear of the robot in its setup posture. Missing props are not added after Genesis
has been built. A robot that cannot
reach the desk gets no unreachable props. Generic tool origins are not certified pinch frames.
For OpenArm, `simulation/openarm_v2/spawn.py` instead checks the official fingertip offset,
calibrated grasp orientation and actual approach waypoints on private official-model data.
The same checks run on documented defaults, random layouts and explicit setup positions.

`simulation/randomization.py` supplies fresh 32-bit seeds and stratified candidate generation.
Explicit seed and `shuffle_sides` options pass through the broker, native runner and both backends.
The default colour/arm assignment can be shuffled, without changing object IDs. The sampled
setup positions are reproducible for the same model; physical task outcomes are independently
observed. Random candidates must differ from their default positions by at least 4cm and keep
10cm between cubes. Sampling failure is reported rather than silently returning a default pose.
Only X/Y and colour/arm assignment are randomised; initial orientation and prop count stay fixed.

An object's `admitted_grasp_arm` is exposed only while its measured position remains within 5mm
of its admitted spawn. The compiler prefers that hand when none is requested; an explicit hand
still wins. Moving an object invalidates the spawn hint. The model prompt now reads imported
capabilities instead of the stale assertion that imported robots support motion only.
`scripts/verify_randomized_layouts.py` separately records private IK admission, settled Genesis
setup and optional physical picks; failed cases keep their seed and measured state.

Imported profiles expose motor-driven relative motion, home and rotary joint angle commands.
`ImportedRobotExecutor` respects source velocity/effort limits and checks actual final errors.
URDF collision surfaces and private aperture sweeps infer opposed jaws, motor directions, open/closed commands and a desk-clear grasp frame. Scorpion has seven arm joints and one rotary jaw driver per side. The common cube size is selected from both jaw apertures and finger dimensions; visual/collision size, mass, spawn height and full-pose approach IK share that size. Geometry inference enables a physical attempt. Each grasp requires loaded contacts on opposed distal pads, contact points consistent with authored surfaces, bounded penetration, motor-driven lift-follow and 300ms of unsupported holding. The desk world enables adjacent-link collisions, the Newton solver, elliptic friction cone, torsional friction and rolling friction. Source torque/velocity limits remain in force, including a rate limit on jaw motor references. No object pose is written during manipulation. Profiles without an opposed actuated mechanism retain motion controls only. The configuration hash includes the URDF and all referenced mesh content; changed assets regenerate the profile and invalidate old physical evidence. Old robot IDs resolve to the regenerated profile so an existing selection survives source repairs.

The imported controller plans back from the closed aperture and its verification lift to an
open-aperture pose, then to the insertion corridor. Both jaw and arm coordinates enter private
collision checks. Small collision corrections use pose equality constraints so avoiding a root
contact does not sacrifice tool height next to the desk. The closure interpolation is checked for
collisions and Cartesian pose error. During execution the observed jaw coordinate selects its
arm seed; closure pauses when the motors have not centred the aperture. A bounded native motor
torque preload maintains contact after the initial position target would otherwise unload.
Lift preflight also covers apertures near 95–105% of object thickness. A fully-closed aperture can
be liftable while the wider loaded aperture meets a root casing. Spawn admission uses the same
loaded-aperture check, and approach seed caches are keyed by object position.
Semantic table regions admit a whole loaded route, including descent, before motion. The controller
executes those checked joint waypoints without solving a different IK branch during transport.
Transit tests multiple clearance heights. Relative moves also trace Cartesian samples rather than
requesting a single endpoint IK jump. The default imported transport lift adds only the missing
clearance above the scaled cube; it does not inherit OpenArm's additional 6cm motion. Retreat height
comes from measured finger bounds and nearby object tops, avoiding an unreachable fixed high pose.
Opening withdraws the moving jaw while holding the arm. Retreat first separates from the fixed
pad along its inferred normal and lifts vertically on a checked Cartesian path; it rejects more
than 2mm of object displacement. A direct joint shortcut previously swept through a released
cube despite its clear endpoint. Final release requires absent finger contacts, desk support,
stability and placement accuracy after retreat. Imported spline knots are allocated by source
joint travel time. `control/path_timing.py` applies forward/backward local speed passes with
motor and tool-space velocity/acceleration limits; a short tight corner does not slow the
entire path. There is no fixed wait per intermediate IK sample. The official OpenArm path
retains its existing timing policy.
Imported numeric policy lives in `robots/policy.py`: tool velocity/acceleration, size-scaled
physics dt (up to 5ms, two substeps), impedance and contact tolerances enter the configuration
hash. Loaded transport shortcuts are checked against both mechanism and payload geometry,
then against the interpolated curve, and selected only when local retiming is faster.
Settling uses a time budget rather than a fixed step count which grows with dt.
The optional `default_armature=None` retains authored inertia without adding Genesis's default rotor
inertia to small fingers. `simulation/runtime_owner.py` gives native runs, tests and standalone
Genesis validators the same process lease; the broker still owns no physics world.

`robots/handover.py` searches cube face/pad orientations, pitch, bite depth and height offsets.
It checks donor travel, receiver loaded-aperture closure, insertion, opening, withdrawal and
independent lift against a combined joint snapshot. A box probe checks that both inferred pads
can actually reach the object before a full jaw sweep is attempted. The object is reobserved
after donor motion; predicted pose is never written into Genesis. Source-limited normal
preload accounts for payload weight and off-centre contact after donor release.
Only a physically completed exchange, including independent receiver lift and 300ms hold,
can write `handover_skills.json`. The configuration-bound recipe stores geometric parameters
and an IK initial guess, not a motor trajectory. Both predicted and reobserved receiving
poses, closure, travel and departure are recomputed and checked on reuse. Rejected recipes
fall back to ordinary search. The executor records cache hits and both planning durations.
The native runner pumps the viewer on the main thread during private planning checks.

Contact surface distances are queried in batches per authored finger mesh. A Schmitt trigger
requires strict distal, opposed, loaded contacts to enter; its small surface-distance exit
band never relaxes normal force, opposition, distal membership or penetration limits. Open,
reset or contact loss clears it. Lift/follow and unsupported physical hold remain separate
acceptance gates.

`robots/placement.py` plans with the measured wrist-to-payload transform. Stable cube faces
and yaw are searched independently of a fixed canonical wrist pose. Robot/desk clearance,
payload/robot clearance, other cubes versus both the payload and robot, and the interpolated
curve all participate. This is a private geometric payload proxy, not an attachment to the
live object. Execution checks contact and payload follow; contacting the reference cube
with the robot aborts placement. Empty-hand retreat can rotate out of an existing pad
contact within a small joint neighbourhood, without increasing its predicted penetration.
Runtime guards reject new contacts and object displacement above 2mm.

`scripts/verify_imported_sequence.py` runs one instruction through the normal planner and
executor in a fresh process, records contact-backed final postconditions and motion timing,
then destroys its scene and exits. It has no interactive process left holding the owner lease.

## Local model adaptation without training

The existing local `qwen3-vl:4b` was inspected through Ollama's `/api/show`. This installation has
architecture `qwen3vl` but template `{{ .Prompt }}`. Normal `/api/chat` calls spent the entire output
budget in the `thinking` field even with `think=false`, leaving no JSON result.

For precisely this positively identified case, the adapter supplies Qwen role delimiters and an
already closed thinking prefix through `/api/generate` with `raw=true`. The output is constrained
by the same JSON schema. Other Ollama templates use `/api/chat`. No model files, weights, global
Ollama templates, or credentials are modified. This is inference-time formatting and validation.

## Physical skills

The controller snapshots the actual Genesis joint configuration by official joint name, including
the lifter and fingers. `simulation/openarm_v2/kinematics.py` evaluates IK candidates on a private
data copy of the already compiled official model, using only forward kinematics and Jacobians.
It never changes the live scene. This distinction matters: Genesis immediately redraws a direct
joint-position write and clears the contact solver's state, even without stepping physics. Trial
poses followed by restoring the start pose would visibly replay the motion before execution.

Joint-limited damped least-squares IK drives the same position actuators and joint paths. If a
redundant arm posture left by a handover is a poor IK starting point, it tries the official spawn
posture as a calculation seed. Only motor commands execute candidates in Genesis; endpoint
verification reads the actual physics state. Direct joint-position writes are reserved for scene
setup and model-fidelity checks.

A motion result measures its settled Cartesian position and orientation. A valid IK solution
that physical collision prevents the motors from reaching returns `MOTION_BLOCKED`. Both arms
receive gravity compensation while either arm moves, so the stationary donor continues holding.
The CPU and GPU paths both read one actual Genesis qpos snapshot and compute the
gravity lever arms with the official mass/COM geometry. Independent tests compare
these torques against Genesis's live link Jacobians. One batched actuator-bias
write supports both arms per five physics steps; redundant controller calls reuse
that update. Joint limits are immutable model data read once at construction.

Native viewer pacing targets 1x wall-clock real time by default, configurable with
`OPENARM_SIM_SPEED`. It is a throughput target, bounded by computation, not a
physics dt multiplier. It does not rescale gravity, force limits or the physical
clock. Actual arm travel uses a separate `OPENARM_MOTION_SPEED` (default 6).
Free transit and carry waypoints form a shape-preserving joint spline with
quintic time scaling; position and velocity references are sent through Genesis's
native combined PD control at up to 4ms intervals. Arm stiffness and inertia-based
damping improve tracking without changing force caps or finger motors. Endpoints
are measured from physics, and contact checks continue during loaded transport.
The controller clears velocity references on completion and interruption.
Large loaded reorientations interpolate the object center and hand attitude
together using the observed pinch offset, rather than swinging a held object
through a single short joint stroke. Receiver insertion and table reorientation
also use continuous waypoints while checking the donor/receiver pinch.

Gripper waits observe actual joint settling, while preserving the two-finger and
lift-follow grasp checks. Calibrated pour-angle/mouth adjustments and the ballistic
launch restore the original actuator response and simulation durations. Upright
bottle transport and throw wind-up use fast transit. Every intervening physics
step still executes; stop checks remain between steps. `scripts/verify_arm_motion.py`
compares measured simulation seconds for approach, grasp and loaded A-to-B travel,
independently of playback. Wine mode retains the production fluid and samples
spillage and airborne volume during the move. `scripts/verify_execution_speed.py`
measures actual native task wall time independently from initial compilation and
language inference, while requiring the physical grasp/place postconditions.
A commanded orientation is retained across carry segments rather than accumulating each new
measurement's tracking error as a new desired orientation.

The fingertip midpoint and gripper limits come from the official hand meshes and keyframe.
`scripts/measure_grasp_geometry.py --check` re-derives the midpoint and checks the constants against
the installed model. Table grasps open, stage above the workspace, enter along the approach axis,
close the official fingers, require both finger links, and perform a 30mm follow test.

For a planned handover, the table pick uses a 15mm rearward tangential bias on the cube face,
leaving room for the other hand. This changes which portion of a face is pinched; it does not
change the mesh or write the cube pose. The grasp still requires contacts and physical follow.

## Direct handover

`simulation/openarm_v2/handover.py` reads the attached MJCF and solves both seven-joint arms and
the cube orientation together. It uses the *measured* donor-to-cube transform, official joint
limits with a margin, and collision meshes. The receiving pads approach the opposite portion
of the same side faces. Candidate poses reject arm-arm and hand-table penetration.
MuJoCo is a model/geometry reader here: no `mj_step` and no second dynamic simulation exist.
Genesis validates every candidate by actually moving, touching, carrying, and releasing.

The runtime protocol is:

1. Keep the donor's real pinch while moving it to the coupled pose and settling.
2. Open the receiving hand. Move to a 120mm standoff outside the held object.
3. Insert along a Cartesian line in 10mm increments, checking the donor's hold throughout.
4. Reject an approach that displaces the cube by over 6mm. Close the receiver and require both fingers.
5. Open the donor and withdraw 80mm along its approach axis. Require no donor-object contacts.
6. Require the receiving pinch, lift the object another 30mm with that arm alone, and measure follow.

A joint interpolation straight from home to the receiving pose was observed to sweep an open
finger through the cube, producing spurious intermediate contacts and losing the grasp. The
standoff and straight insertion were necessary; endpoint IK and a two-finger contact list alone
did not establish a successful handover.

For placement, the received grasp returns to the table attitude by interpolating rotation while
keeping the cube centre high. Carrying uses Cartesian segments of at most 25mm, followed by
measured object-position correction. This avoids a joint-space arc dipping through the other
cube. Placement refuses an occupied target rather than accidentally stacking objects.

## Execution, recovery, and verification

`execution/task_executor.py` observes before and after each skill and records the evidence with
its action index. A failed table approach or empty pinch can be reacquired once from the current
measured state. The native caller now wraps this executor in `agent/task_agent.py`.
It binds references from observed contacts/positions, then uses `planning/preparation.py` to
satisfy compiler-reported empty-hand requirements using physical placements and guarded parking.
Pronouns are frozen before staging another object, so preparation cannot change the antecedent.

Every new prompt starts with a fresh Genesis snapshot, including current supports, contacts and
hand occupancy. Completed object arrangements and discourse survive the task boundary. After
object manipulation, empty arms return home before success is reported; requested holds and
explicit arm-position commands retain their requested final state. Home routing uses the measured
posture and current objects. If objects occupy the model's nominal home configuration, a clear
nearby rest posture is selected and recorded instead. OpenArm screens sampled routes in private
official-model FK data, with observed object poses and positive object clearance, then monitors
Genesis contacts and object displacement during motor execution. The cube approach likewise selects
reachable overflight heights from the current layout. These are sampled geometric checks, not a
second dynamics engine or proof of continuous collision freedom. Imported robots retain their own
approach implementation and collision planner.

After eligible rigid-cube failures, the supervisor admits an independently compiled remaining
suffix, free-arm contact clearance/parking followed by same-scene replanning, or an alternate hand
for an unspecified single pick. Ordinary IK, path and pinch failures never certify a reset.
Only after those alternatives are exhausted can missing/nonfinite object state or an observed
fall below the tabletop admit a reset, within the currently implemented tabletop capabilities.
`AgentPlanner.assess_failure` chooses only from the admitted tools using fresh measured facts;
provider failure uses a labelled deterministic policy. At most four attempts and one reset are
allowed. A reset discards progress and is explicitly recorded; it is not evidence of success in
the original layout. Object IDs and explicit roles remain bound. Explicit preservation, fluid
operations, throws and relative/joint increments cannot trigger automatic reset/replay. Stop cancels recovery.
Original final predicates are independently measured after a resumed suffix. Each restart uses
a new scene epoch for unmentioned-object displacement checks, while retaining all previous results.
Homing rechecks the final rigid-object predicates, and a homing failure never replays a completed task.
`agent_trace`, `agent_attempts`, `agent_recoveries`, `post_task_homing` and `verification.scene_resets`
pass through the broker into `/simple`. Scene keywords cannot replace a world with task history.
See [task supervisor design](TASK_AGENT.md) for the acceptance checks and limits.

The discourse context stores only the last object, hand, and released target. It advances from
successful execution steps and is cleared with a scene reset. It is a reference aid, not evidence
of ownership; hand occupancy is always observed from Genesis contacts.

`verification/goal_verification.py` checks every final object predicate, including objects placed
earlier in the task. Holding requires both fingers and an elevated object. A circular zone contains
all projected collision vertices, not merely the object centre. The backend exposes the zone's model
radius and the object's current world-space collision footprint; `skills/placement_geometry.py` owns
containment for live verification, snapshot planning and candidate-local slack. Missing geometry is
unknown, never containment. Unbounded table point goals retain a centre tolerance of 40mm. Placement
also requires vertical error <=50mm, no finger contact, linear speed <20mm/s and less than 2mm
displacement over 100 physics steps (100ms in the official cube scene, longer with a larger physics
timestep). Snapshot goal checks are planning observations, not this final settling test. Candidate IK
and typical carry-error estimates do not certify transport; only a position-only controller refusal
may be relaxed within the candidate's slack, followed by a live footprint recheck. Safety refusals and
unknown errors are retained. Implicit-current-seed IK results are not cached across arm movement.
Unmentioned objects must stay within
6mm of their initial positions. The displayed result includes measured errors and tolerances.
A truncated plan or an unfinished skill cannot become a success just because some final position
happens to match.

## Broker and UI

`run_genesis_gui.py` registers an owner before constructing Genesis, preventing duplicate native
viewers. The broker accepts snapshots and results only from its registered owner; the destructive
queue-read endpoint also checks the owner ID. Planning runs in a worker on an immutable scene
snapshot, keeping native macOS rendering on the main thread. Only that main thread drives Genesis.
A stop during planning can be reported without allowing a late language response to move motors.

The operator page at `/` and `/simple` shows the entire interpreted program, assumptions, current
step, actual provider, measured hand occupancy, verification, and failures. Queued resets and stop
requests remain pending until acknowledged by execution. `/api/scene` serves the viewer's latest
snapshot and returns 503 while none exists; the backend never invents a scene.

The native viewer also supports `--headless` and `--once` for testing the same broker path without
a window. `scripts/verify_language_tasks.py` exercises the actual planner and executor and writes
inspectable JSON. Existing official-model fidelity and position-grid tests remain applicable.

## Dynamic manipulation and liquid scene

The task schema also contains `throw` and `pour`. A cube throw acquires the cube,
commands an accelerating upward joint stroke, and opens the actual fingers. It does
not set the cube velocity. Verification independently searches the recorded Genesis
contacts/positions/velocities for an upward contact-free interval, a measured apex,
and gravitational acceleration. A dropped cube or a contact-supported lift fails.
The default requested rise is 30mm measured after release.

Wine work uses a separate scene profile with the same attached official robot/cell,
a free bottle, a fixed receiving glass, and red SPH particles. The bottle and glass
are Innerscene CC0 assets; unchanged GLBs, source hashes, and reproducible open-vessel
mesh derivatives are included in `assets/wine`. Hollow material shells couple to
SPH through SDFs; wall friction is 0.2 on the bottle and 0.8 on the glass to
approximate a dissipative wet boundary at this coarse resolution. Convex body/neck proxies on the same physical bottle provide rigid
gripper/support contacts without filling the liquid cavity. No attachment or pose
tracking constraint holds the bottle. Bottle acquisition retracts behind the body
before moving sideways, since a cube-style overflight hits the tall neck.

`scene_selection.py` selects the workpiece profile before language grounding. The
native owner closes its previous scene and creates the new one on its main thread;
it never creates a second runtime. Switching requires empty hands and clears the
reference context. `PREPARING_SCENE` and the owner's startup lease cover compilation.
The wine profile uses an available GPU by default (Metal on this Mac), unless
`GENESIS_USE_GPU` explicitly selects a device. Robot gravity geometry is evaluated
from the actual observed joint snapshot to avoid per-link GPU transfers; this is
forward geometry only, with Genesis retaining every dynamic state and payload force.

Wine measurement counts active particles inside the transformed vessel cavities and
reports reference volume in mL from the actual Genesis SPH reference particle volume (0.8 times spacing cubed,
3,600 particles, 45mL initially, with 2.5mm spacing). It separately
reports particles in the bottle, glass, flight, and on the table. These are coarse
SPH volume estimates, not a calibrated real-wine material model. Liquid moves only
through gravity, pressure, and rigid/SPH coupling. Particle/vessel setters are
restricted to scene setup/reset. `scripts/verify_dynamic_tasks.py` runs language,
compilation, physical skills, and independent event/volume verification together.
Containment uses distance to the rotational cavity profile with a particle-radius
margin, including the sloped floor. Padding only the interpolated radius wrongly
classified near-floor particles as spills. Bottle/glass/flight/spill sets remain
disjoint and all active particles are counted. Spill checks include acquisition
and transport and allow at most 0.1mL in the entire task.

Vessel MJCF collision geoms use group 3, outside Genesis's visual groups 0–2.
Alpha zero alone does not keep a collision geom out of the imported visual set.
The transparent visual meshes contain a single outward-facing skin with back-face
culling: the native rasterizer sorts objects rather than the faces of a hollow
transparent shell, so overlapping inner/outer walls otherwise produce triangular
blending artifacts. The watertight collision/SDF shells retain their complete
cavities and are unchanged by this display preparation. This is rasterized
transparency, without optical refraction. Base, stem, and bowl are separate visual
geoms so that the rasterizer can order their transparent draw calls. The wine
camera includes the entire glass.

SPH uses `vis_mode="recon"` with a smooth splashsurf surface of the observed render
particles, not a separate fluid simulation. `LiquidSurfaceRenderer` adapts this
scene's Genesis 1.4.4 SPH mesh upload. A clean CPU forkserver preloads imports;
each reconstruction job exits after returning the mesh, bounding its native heap.
Only one job may be outstanding; frame sequence checks and explicit reset discard
stale results. Native updates are asynchronous; offscreen validation waits for
the current surface. No installed Genesis code or global renderer functions are
modified. Reconstructed geometry never affects particle positions or measured mL.

Wine stepping uses 2ms simulation steps with 32 substeps and WCSPH. The rigid
solver uses Newton with convex contact resolution and `impratio=10`; the default
elliptic signorini combination produced invalid forces on Metal when the initial
glass interfered with the open fingers. The glass is now outside the spawn sweep.
The default cube profile retains its existing 1ms solver configuration.
The viscosity coefficient is 0.003 and surface-tension coefficient is 1.5e-4 for
resolved water-like flow at this scale; these are not calibrated wine properties.
The scene validates Genesis 1.4.4's explicit-viscosity bound
`substep_dt <= 0.01 * support_radius**2 / mu` before opening a viewer. Changing
spacing alone from 4.5mm to 2.5mm with the former mu=0.003 and 0.5ms substep
violated that bound and produced the rejected exploding configuration. Hollow
SDF walls use 0.4mm cells (128–512 resolution) to resolve the thin vessel material.
The SPH neighbor hash uses 32 cubed buckets (`hash_grid_res=(0.16, 0.16, 0.16)`
with 5mm cells), instead of the default 150 cubed. The simulation bounds remain
unchanged. Genesis filters bucket candidates by actual distance, including across
hash wraps, so this reduces empty-bucket work without clipping escaped liquid or
changing the support radius. CPU/Metal timings are diagnostics, not a promise of
real-time fluid simulation.

Pour control observes the bottle-to-wrist transform and corrects the measured
mouth position, holds the angle once flow begins, and meters liquid at 20ms
intervals before increasing tilt. Explicit motion durations include interpolation
time. Closing keeps the mouth over the bowl until the opening points upward; only
then does the bottle move away. Final checks require measured glass volume,
bounded total spill, zero airborne liquid, particle conservation, release, and a
stable upright bottle at its starting position. Existing spills remain in the
reported total; incremental spill is recorded separately. Nonzero volumes are
shown to four decimal places, with a nonzero lower-bound label below that scale.
Measured vessel clearance must be nonnegative as well as having safe planned
clearance. Held-vessel paths additionally sample actual finger contacts and measured shell
clearance every 20ms during interpolation, preserving the strict abort on intersection.
Vessel motion uses quintic time interpolation with zero endpoint velocity and
acceleration. Near flow onset the tilt increments are 2 degrees; the mouth is
aimed over the receiving opening, 18mm above the rim. The neck and bowl must keep
at least 1mm of planned clearance, checked against samples of the actual glass
shell and the bottle's physical contact proxies. A previous fixed-vessel fixture
put the neck through the bowl wall; its low-spill result is invalid and is not
robot-task evidence. Actual clearance is also recorded after each bottle motion.
Closing anticipates the measured outflow during the motor's stopping interval.
Flow holds last up to two seconds before increasing the tilt again. Closure first
raises the opening to 85 degrees, then returns upright in stages, keeping the last
liquid above the receiving opening.

The opening sweep from 2 to 106 degrees is now one 3.4-second joint trajectory through 53
body-pose waypoints. A measured body-to-control-point transform maps the moving mouth path
to wrist position and orientation. PCHIP joint interpolation avoids the former stop and settle
at every tilt angle. Endpoint mouth correction and metered 108–118 degree flow control remain.
Closing uses the calibrated separate waypoints: an attempted combined closing path was rejected
by the actual clearance gate and is not used. Fluid parameters and physical time are unchanged.
Upright vessel transit also bounds the quintic body's planned peak speed to 0.65m/s and peak
acceleration to 4m/s², independently of the general arm speed multiplier. A measured failure
showed that a 0.6-second return divided by six lost finger contact with the partially filled bottle.
Mouth corrections retain a 0.12-second physical duration. These limits concern the commanded
body path; final contact and object-follow verification still reads actual Genesis physics.

Implementation references: [Genesis SPH setup](https://genesis-world.readthedocs.io/en/latest/user_guide/physics/beyond_rigid_bodies.html),
[SPH materials](https://genesis-world.readthedocs.io/en/latest/api_reference/engine/material/sph.html),
[rigid/particle coupling](https://genesis-world.readthedocs.io/en/latest/user_guide/theory/coupling/index.html),
and [the exact v1.4.4 SPH solver](https://github.com/Genesis-Embodied-AI/genesis-world/blob/v1.4.4/genesis/engine/solvers/sph_solver.py).

Informal Japanese upward-release phrases and bounded noun-only wine requests also
have labelled deterministic parses. Unknown trailing tasks still fail. For model
programs, an unspecified wine hand is selected from observed ownership/geometry,
not a model's arbitrary default. A redundant unspecified bottle placement directly
after a pour is merged with that skill's measured return. Model assumptions that
claim success are discarded; only the physical verifier can establish completion.

The native owner installs a step observer after scene construction. Between every
completed physics step it checks the cached stop request and publishes the usual
heartbeat. Long SPH gripper/settling waits therefore do not starve the broker or
delay cancellation until the entire simulated wait finishes. An interrupted
transit clears its velocity reference and holds the observed joint position.
The measured object/particle state is retained; cancellation never resets it.
