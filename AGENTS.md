# Sim-Agent working rules

- The project root is one checkout per machine: `/Users/syun/Sim-Agent` (macOS) and
  `/home/yuu/Documents/Sim-Agent` (this Linux checkout). Do not create a second root on either machine.
- Development environment on the Linux checkout: `uv` (installed at `~/.local/bin/uv`), managed
  Python 3.13 pinned by a machine-local, gitignored `.python-version` (this machine's system Python
  is out of the supported range), and the `.venv/` created by `uv sync`. Run tests with
  `uv run pytest -q` from the project root.
- Use the official OpenArm v2 model; do not substitute another robot.
- The simulation engine is [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world); it is the
  authoritative source for robot/object state. The official `openarm-mujoco` model description is the
  authority for names, keyframe, actuator mapping and grasp geometry, and is attached, never copied.
- Never commit `.env` or expose credentials through logs/APIs.
- Clearly label the deterministic planning fallback (used when the AI planner is unavailable).
- Grasping is physical contact: the fingertip pads pinch the object, the grasp is verified from
  finger-object contacts and from the object following the gripper, and success is never faked by
  writing the object's pose (the only object pose writes are scene reset and setup).
- Only report features as verified after running the relevant checks.
- Estimate CPU physics checks from the measured post-optimization configuration, not the engine name.
  On this Linux host (2026-11-12), the 29 Genesis-fixture tests for the official cubes scene passed
  with one CPU thread and a 2 GiB cgroup cap; measured cgroup peak was 1.87 GiB. Only the camera and
  visual-only meshes were disabled, with collision geometry/inertial metadata checked unchanged.
  Do not assume a 4 GiB/heavy requirement for that configuration. This is not a budget for rendering,
  GPU work, other models or larger runs: refresh the resource gate and measure their own footprint.
- Brain/Body separation (`backend/app/body/`): the planner/Brain specifies semantic targets, pose freedoms
  (e.g., `free_z_rot`), and safety/fluid constraints rather than hardcoded waypoint recipes or fixed angle
  tables; the Body/Cerebellum solves minimum-effort `q_now`-anchored trajectories and closed-loop
  contact/fluid servos while keeping Genesis physical-contact truth and verification intact.

