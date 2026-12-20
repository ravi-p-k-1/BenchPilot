# CLAUDE.md — BenchPilot

You are helping Ravi build **BenchPilot**, a simulated lab-automation robot cell, as a
portfolio project for robotics software roles. Read `docs/PLAN.md` (the full plan) and
`docs/HANDOFF_STATUS.md` (where we are) before doing anything.

## How we work
- Work one milestone at a time from `docs/specs/<ID>.md`. If a spec doesn't exist for the
  next milestone, draft it first (goal, deliverables, done-when, out-of-scope) and wait
  for Ravi's OK before building.
- Small steps; run it; commit after each working step with a clear message.
- At the end of every session, update `docs/HANDOFF_STATUS.md` (done / in progress /
  next step / open questions) and append decisions, bugs and fixes to `NOTES.md`.
- Ravi must be able to explain every line in an interview. Prefer simple, readable code
  over clever code; explain non-obvious choices in comments or NOTES.md.
- **Part C control laws (PID, OSC/impedance): Ravi writes them.** You review, explain and
  help debug; don't write the core control law unless he asks.

## Locked decisions (see PLAN.md §2 — don't change silently)
- MuJoCo everywhere; `assets/scene.xml` is the single source of truth for Part A and Part B.
- Franka Panda from mujoco_menagerie, gripper widened to ≥ 90 mm opening.
- Physics 0.002 s; control/record 30 Hz.
- State = 7 joint positions + gripper width; action = 7 absolute joint position targets +
  gripper target. Images 240×320 (`front` required, `wrist` optional).
- All rates, sizes, camera names live in `bench_pilot/config.py`; import, never hard-code.
- Python 3.12; LeRobot pinned (see `requirements.lock`); dataset format v3.0.
- ROS 2 Jazzy; `ros-jazzy-mujoco-ros2-control` from apt; MoveIt 2; BehaviorTree.CPP v4.

## Environment
- WSL2 Ubuntu 24.04. Repo lives at `~/BenchPilot` (Linux filesystem, not `/mnt/c`).
- Laptop GPU: RTX 2050, 4 GB — fine for inference and rendering, not for real training.
- GPU training runs on AWS EC2 (g6.xlarge, Spot). Ravi launches/terminates instances;
  you write the scripts in `cloud/`. Every script that creates resources must have a
  matching teardown script.

## Hard rules
- Never commit secrets, AWS keys, `.env` files or HF tokens. Use `aws login` /
  environment variables. Add patterns to `.gitignore` up front.
- Never commit large binaries (datasets, checkpoints, videos) — they go to S3 / HF /
  local `data/` (gitignored).
- Use only public tools, models and data. Nothing from Ravi's employer.
- Don't push to a public remote or publish to Hugging Face until Ravi confirms the
  contract check is cleared.
- Don't add dependencies without noting why in NOTES.md; pin versions.

## Testing
- Unit tests in `tests/` (pytest). Physics/scene tests run headless.
- The scripted expert must hit ≥ 95% success on 100 seeds before it's used for data.
- Every eval uses the fixed held-out seed list in `bench_pilot/config.py`.
