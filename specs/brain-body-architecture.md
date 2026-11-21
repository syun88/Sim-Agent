# Brain + Body Architecture Specification (OpenArm v2 / General Manipulation)

## 1. Problem Statement & Baseline Evidence

The legacy execution pipeline in [`robot_skills.py`](file:///home/yuu/Documents/Sim-Agent/backend/app/skills/robot_skills.py) couples semantic planning with hardcoded motor procedures across 17 `PlanStep` skills. A detailed kinematic & Genesis physics audit on **seed 22** (`cubes` scene) and the `wine` scene revealed five systemic inefficiencies:

| Task / Phase | Legacy Behavior | Measured Baseline Cost (Seed 22) | Root Cause |
| :--- | :--- | :--- | :--- |
| `approach_object` | Mandatory climb to `STAGING_ALTITUDE=1.24m` + `0.10m` overfly | `0.383 m` EE, `4.27 rad`, `10.88 s` (5x straight-line) | Fixed waypoint recipe ignores clear corridors & `q_now` |
| `grasp_object` + `lift_object` | Separate `0.03 m` verification lift then `0.06 m` lift | `0.090 m` EE, `0.93 rad`, `1.24 s` | Duplicate stop-and-go lift legs |
| `handover_object` | `legacy_clip` `[0.52, 0, 1.1265]`, `home`-seeded IK, serialized moves, 12-step insertion | `9.40 rad` combined (`~95°` wrist twist), `12.58 s` | `handover.py` optimizes residual around `home`, ignores `q_now` and free Z yaw |
| `move_to_target` | `_align_for_placement` 8-step arc back to `GRASP_ROTATION`, then 11 serialized carry segments | `0.471–0.491 m` EE, `9.30–9.63 rad`, `10.56–11.15 s` | Rigid wrist attitude (`GRASP_ROTATION`) despite circular zone Z-symmetry |
| `park_empty_arm` | Forces arm to `model_home` or `canonical_1` | `5.13 rad` (donor) / `8.78 rad` (`503°`, Task 2 receiver) | Ignores minimum-effort collision-clear idle states |
| **Total (Seed 22 Cubes)** | **Task 1 (Red→Blue) / Task 2 (Blue→Green)** | **Task 1: `34.71 rad` / Task 2: `41.92 rad`** (`31.13 s` wall) | Monolithic skill recipes |
| **`pour_liquid` (`wine` scene)** | Hardcoded `angle_pose` (`2..106°` sweep) & `1.021 + 0.210cos + 0.0263sin` | `POUR_SPILL` (~`1.5 mL` spilled, only `3.1 mL` in glass) | Blind open-loop tilt to `106°` without real-time fluid feedback |

---

## 2. Core Design: Brain vs. Body (Cerebellum) Separation

Biological motor control separates **what goal & physical constraints must hold** (Brain / Cortex) from **how joints, contacts, clearances, and continuous closed-loop corrections achieve it with minimal effort** (Body / Cerebellum).

```
┌─────────────────────────────────────────────────────────────────────────┐
│ BRAIN (backend/app/body/brain.py)                                       │
│ - Reads observed world state & semantic TaskProgram / instruction       │
│ - Produces declarative BodyGoal list + PoseFreedom + SafetyConstraints  │
│ - Never chooses joint angles, staging altitudes, or tilt angle tables   │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ BodyGoal / Constraints
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BODY / CEREBELLUM (contracts.py, solver.py, primitives.py)              │
│ 4 Universal Contact-Mode Primitives:                                    │
│  1. transit               (empty-limb min-effort clear motion / retreat)│
│  2. engage_contact        (freedom-aware pinch + integrated verify lift)│
│  3. transport_constrained (PlaceConstraint / TransferConstraint /       │
│                            PourConstraint closed-loop servo)            │
│  4. release_contact       (physical unpinch + minimal clear retreat)    │
│                                                                         │
│ Minimum-Effort Solver (solver.py):                                      │
│ - q_now-anchored IK with nullspace effort minimization (min Σ w|Δq|_1)  │
│ - Free-DOF exploitation (e.g., free_z_rot for zone placement/handover)  │
│ - Combined MuJoCo + generic AABB swept collision clearance checks       │
│ - Parallel bimanual handover staging & coupled min-effort meeting search│
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Motor Commands (Genesis authoritative)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ SIMULATION & VERIFICATION (SimulationBackend + goal_verification.py)    │
│ - Genesis World remains the sole truth for poses, contacts, and SPH     │
│ - No pose writes; pinch verified by finger contacts & lift follow       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data Contracts (`backend/app/body/contracts.py`)

- **`ContactMode`**: `FREE_TRANSIT`, `PINCH_ENGAGE`, `PINCH_TRANSPORT`, `POUR_CONTROL`, `CONTACT_RELEASE`.
- **`PoseFreedom`**:
  - `free_z_rot: bool`: Allows arbitrary yaw around world Z at target/handover (exploiting circular zone & cylindrical vessel symmetry).
  - `symmetric_faces: int`: Rotational symmetry order (`4` for cube, `0`/continuous for cylinder/bottle).
  - `allowed_tilt_deg: tuple[float, float]`: Upright vs. tilt bounds.
- **`SafetyConstraints`**:
  - `min_obstacle_clearance_m`: Default `0.020 m` for non-contact obstacles (using both MuJoCo geom distances and generic `object_bounds` envelopes so dynamically spawned vessels like `wine_bottle`/`wine_glass` are always protected).
  - `preserve_stationary: bool`: Guard resting non-target objects (`< 0.006 m`).
- **`BodyGoal`** variants:
  - `PickAndPlaceGoal(obj, target_region, preferred_arm=None, freedom=PoseFreedom(free_z_rot=True, symmetric_faces=4))`
  - `HandoverGoal` (automatically derived inside `BodyExecutor` / `Brain` whenever picking arm cannot reach destination with `free_z_rot`, or explicitly requested)
  - `PourGoal(source_vessel, target_vessel, target_volume_ml=20.0, max_spill_ml=0.1, upright_return=True)`
  - `SafeRetreatGoal(arms)` (minimum-effort clear parking)

---

## 4. The 4 Universal Primitives & Minimum-Effort Solver

### 4.1 `solver.py`: Minimum-Effort Kinematics & Planning
1. **`solve_minimal_ik(env, arm, pos, rot, q_now, free_z_rot=False, ...)`**:
   - Uses `OfficialArmKinematics.evaluate_into` in a damped least-squares loop with **nullspace minimum-effort projection** (`-alpha * (I - J^+ J) @ W @ (q - q_now)`).
   - When `free_z_rot=True`, evaluates yaw samples (`0, ±15, ±30, ... 180°`) and picks the reachable solution with `margin >= 0.02 rad` and **minimum joint effort `Σ w_j |q - q_now|_1`** (weighted slightly higher on distal wrist roll/yaw so wrist flips don't happen needlessly).
2. **`plan_minimal_transit(env, arm, q_goal, ...)`**:
   - First tests the direct 2-point spline `[q_now, q_goal]` for kinematic + generic AABB collision clearance (`min_clearance >= 0.020 m`).
   - Only inserts a midpoint lift (`dz = 0.04, 0.08, 0.14 m`) or retreat waypoint if the direct spline is blocked.
3. **`plan_minimal_handover(env, giver, receiver, obj, ...)`**:
   - Searches a continuous bridge of meeting points between `obj_now` and the destination side (plus midline), optimizing **coupled IK anchored to `(q_giver_now, q_receiver_now)`** (`0.002 * (q - q_now)`) instead of `home`, allowing arbitrary cube Z-yaw (`[0, ±90, 180]`) and opposed receiver grasp geometry.
   - Ranks collision-free candidates (arm-arm clear, table clear, receiver standoff clear, donor withdraw clear) by **combined joint displacement `||q_giver - q_giver_now||_1 + ||q_receiver - q_receiver_now||_1`**!
4. **`plan_minimal_safe_retreat(env, arm, min_clearance_m=0.040)`**:
   - Evaluates: (a) staying put if already `>= min_clearance_m` from all objects, (b) minimal local retreat (`4–8 cm` away/up), (c) partial interpolations toward `home` (`25%, 50%, 75%, 100%`), picking the **minimum `Σ|Δq|` posture** that leaves every object safely clear.

### 4.2 `primitives.py`: Closed-Loop Execution & Unknown-Task Pouring
1. **`transit`**: Smooth quintic spline (`planned_joints` + `duration` passed to `OpenArmV2Controller.move_to_site`), avoiding unnecessary dwell stops.
2. **`engage_contact`**: Chooses the collision-free grasp yaw nearest `q_now`, transits smoothly to `standoff`, closes onto `pinch`, closes fingers, and performs a single integrated `0.045 m` verification+clearance lift.
3. **`transport_constrained`**:
   - **Placement (`PlaceConstraint`)**: Carries directly to destination inside `placement_region` using `free_z_rot=True` (zero `_align_for_placement` wrist-twist!) in **one continuous smooth spline**.
   - **Transfer (`TransferConstraint`)**: Drives `giver -> meeting` and `receiver -> standoff` **in parallel** when kinematically collision-free (falling back to sequential if tight), executes one continuous Cartesian insertion spline, adaptive pinch check, donor release + withdraw, and receiver hold verify.
   - **Pouring (`PourConstraint`)**: Implemented via [`fluid.py`](file:///home/yuu/Documents/Sim-Agent/backend/app/body/fluid.py) (`VesselProfile` + `FluidPourModel`), replacing hardcoded `angle_pose` tables with first-principles fluid physics:
     - **Free-Surface Hydrostatics & Spillover Onset**: Integrates planar liquid volume inside the vessel's inner cavity profile (or generic AABB bounds) to compute the equilibrium spillover-onset angle $\theta_{\text{onset}}(V)$ dynamically as `bottle_ml` drains (`95.7°` at `42.26 mL` → `99.3°` at `22.60 mL`).
     - **Torricelli Exit Velocity & Parabolic Ballistic Aiming**: Computes hydrostatic head above the neck crest $h_{\text{head}}(\theta, V)$, exit velocity $v_{\text{exit}}$, and free-fall jet carry $\Delta \vec{r}_{\text{jet}}$, aiming the mouth smoothly upstream of the receiving vessel center while guaranteeing `vessel_clearance >= 2.5 mm`.
     - **Slosh-Bounded Dynamics & Adaptive Closing Reserve**: Limits angular velocity/acceleration via the first lateral slosh mode ($\omega_1 = \sqrt{1.841 g / R}$), regulates tilt from measured `d(bottle_ml)/dt` (easing back on surge, re-tilting as volume drains), and predicts drain-during-closure volume (`adaptive_closing_reserve_ml`) before tilting upright and returning cleanly.
4. **`release_contact`**: Opens gripper, verifies zero finger contacts, and performs a minimal clear retreat.

---

## 5. Verification & Measured Live Genesis Results

1. **Unit & Lint Checks**: [`test_body_prototype.py`](file:///home/yuu/Documents/Sim-Agent/backend/tests/test_body_prototype.py) + full repository `pytest` suite.
2. **Seed 22 Cubes (`OPENARM_BODY_PROTOTYPE=1` vs Baseline)**:
   - Task 1 (Red→Blue): `success=True`, `34.707 → 14.213 rad (-59.0%)`, EE `2.1204 → 0.9037 m (-57.4%)`, `4.49 s`.
   - Task 2 (Blue→Green): `success=True`, `41.917 → 13.964 rad (-66.7%)`, EE `2.4460 → 0.8648 m (-64.6%)`, `3.34 s`.
   - Total wall time: `31.13 s → 7.83 s` (~4.0× faster), physical 4-point finger-mesh pinch verified (`~17.7–19.5 N`, `0` pose-write cheats, `0` weld constraints).
3. **Wine SDF Coupling Discovery & Unknown-Task Wine Pour (`"wineをgrassにこぼさずにきれいに注ぐ"`)**:
   - At `1.0 mm / max_res=160`, Genesis builds `cell_z = 1.585 mm` vs the bottle's `1.39 mm` sloping shoulder wall, collapsing the shoulder SDF barrier to `-0.277 mm` (`< coup_softness = 0.30 mm`) and causing SPH tunneling at `z_local = 82..94 mm` starting at `100°` before flow reaches the mouth (`32` wall-leaked particles at `104°`).
   - At `0.7 mm / max_res=240` (`cell_z = 1.055 mm`, shoulder `min_sdf = -0.36..-0.50 mm`), [`FluidPourModel`](file:///home/yuu/Documents/Sim-Agent/backend/app/body/fluid.py) + OpenArm (`physical-friction-pinch`) achieved:
     - **`poured_ml = 19.6539 mL`** (requested `20.0 mL`), **`spilled_ml = 0.0 mL`**, **`in_flight_ml = 0.0 mL`**
     - **`minimum_vessel_clearance_mm = 2.90 mm`**, **`bottle_released = True`**, **`bottle_returned = True`**, **`contract_status = "SATISFIED"`**.
4. **Wine SPH / Rigid Coupling Acceleration (Measured 2026-11-21, CPU backend, `MemoryMax=4G`, 1,232 particles)**:
   - Coarser SPH timesteps (`substeps=9 / 333 us / mu=0.0006` and `substeps=16 / 187.5 us / mu=0.0015`) leaked particles through the upright bottle bottom wall (`z_local = -79.63 mm`) during lift, even with stock Genesis (`OPENARM_WINE_FAST_COUPLING=0`).
   - Keeping `substeps=20` (`sph_dt = 150 us`, `mu=0.002`, `xsph=0.0`) with [`WineWorld.optimize_coupling`](file:///home/yuu/Documents/Sim-Agent/backend/app/simulation/genesis_backend/wine.py) (`16^3` bitwise SpatialHasher + Verlet neighbor list, fused WCSPH kernels, bounding-sphere + coarse `4^3` SDF pruning) and `rigid_every=2` (`rigid_dt = 0.30 ms`) achieved:
     - **100-step steady-state benchmark**: `46.10 ms sim / wall s` (`65.08 ms/step`, stock Genesis) → **`234.18 ms sim / wall s`** (`12.81 ms/step`, **5.08× faster**), `overflow_builds = 0`, `nan = 0`.
     - **Full 37 mL E2E pour (`"wineをgrassにこぼさずにきれいに注ぐ"`)**: `SUCCEEDED`, `poured_ml = 37.4556 mL`, `spilled_ml = 0.0 mL`, `in_flight_ml = 0.0 mL`, `minimum_vessel_clearance_mm = 2.85 mm`, `bottle_released = True`, `bottle_returned = True`, `105.79 s` wall (`239.4 ms sim / wall s`, `overflow_builds = 0`).
     - **20 mL E2E pour (`"wineをgrassに20mlこぼさずに注ぐ"`)**: `SUCCEEDED`, `poured_ml = 19.3109 mL`, `spilled_ml = 0.0343 mL` (1 particle), `in_flight_ml = 0.0 mL`, `minimum_vessel_clearance_mm = 2.85 mm`, `bottle_released = True`, `bottle_returned = True`, `86.74 s` wall (`overflow_builds = 0`).

