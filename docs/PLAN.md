# BenchPilot — Project Plan

> A simulated lab-automation robot cell: a robot arm moves microplates between lab
> instruments, learns pick-and-place from teleoperated and scripted demonstrations,
> runs multi-step lab protocols with error recovery, and accepts plain-English
> requests through an AI agent layer (MCP) where **AI proposes, code verifies**.

- **Owner:** Ravi Kakadia
- **Purpose:** portfolio project for entry-level Robotics Control Software Engineer roles
  (biotech lab automation); reusable for robot learning, simulation, controls and
  agentic-AI-in-robotics roles.
- **Constraint:** no physical hardware; everything runs in simulation.
- **Status file:** `docs/HANDOFF_STATUS.md` (update at the end of every session).

---

## 1. What we are building (one paragraph)

One MuJoCo scene contains a 7-DoF arm (Franka Panda), a pickup deck, a plate reader,
an incubator and a plate hotel/rack, plus SBS-format microplates. **Part A** records
human (teleop) and scripted demonstrations in LeRobot format and trains ACT and
Diffusion Policy on AWS GPUs, with a fair experiment comparing human vs. scripted data.
**Part B** wraps the same scene in ROS 2 (ros2_control + MoveIt 2), runs protocols with a
behavior tree, recovers from injected failures, lets the learned policy replace the
scripted pick skill, and exposes a REST API and an MCP server. **Part C** implements
joint-space PID and operational-space/impedance control by hand and compares them.

---

## 2. Locked decisions (change only deliberately; log changes in NOTES.md)

| Topic | Decision | Why |
|---|---|---|
| Simulator | **MuJoCo for everything.** Gazebo only as a fallback. | The learned policy must see identical images/physics in Part A and Part B. |
| Robot | **Franka Panda + hand** from `mujoco_menagerie` (`franka_emika_panda`). | Gripper included; position actuators map cleanly to joint targets. |
| Gripper stroke | Widen finger joint range so the opening is ≥ 90 mm (stock Panda ≈ 80 mm). Document as a "lab plate gripper". | An SBS microplate is 127.76 × 85.48 mm; the stock hand cannot open wide enough. |
| Plate | SBS/ANSI footprint 127.76 × 85.48 × 14.4 mm, ~50 g, box geom + optional visual skirt. | Realism; interviewers in lab automation will notice. |
| Single source of truth | **`assets/scene.xml`** (+ includes) loaded by BOTH the Part A Python env and `mujoco_ros2_control`. | Prevents sim mismatch. |
| Physics timestep | 0.002 s | MuJoCo default; stable contacts. |
| Control/record rate | **30 Hz** (policy step = 1/30 s ≈ 16 physics steps) | Standard LeRobot rate; same in A and B. |
| Observation | `observation.state` = 7 joint positions + 1 gripper width (8). Images: `front` fixed camera (required), `wrist` camera (optional, decided after the rendering benchmark). Resolution **240×320** (H×W). | Small images keep rendering and training fast. |
| Action | `action` = 7 **absolute joint position targets** + 1 gripper target (8). | Maps 1:1 to a ros2_control `forward_position_controller` in Part B. |
| Teleop | **Cartesian end-effector** control (keyboard first, gamepad optional) → damped-least-squares IK (or the `mink` library) → joint targets recorded as actions. | Smooth, fast human demos; still joint-space actions. |
| Python | **3.12** (matches ROS 2 Jazzy on Ubuntu 24.04; LeRobot requires ≥ 3.12). One venv created with `--system-site-packages` later so `rclpy` and `lerobot` coexist. | Avoids a two-environment bridge in Part B. |
| LeRobot | Pin **0.6.x** (exact version recorded in `requirements.lock`). Dataset format v3.0. | Format changed across releases; EC2 and laptop must match. |
| ROS | ROS 2 **Jazzy**, `ros-jazzy-mujoco-ros2-control` from apt, MoveIt 2, BehaviorTree.CPP v4, Foxglove. | Current LTS-aligned stack; apt avoids source builds. |
| Cloud GPU | **g6.xlarge (NVIDIA L4)** by default, Spot, checkpoints to S3. | T4 too slow for Diffusion; L4 runs ACT in ~1–2 h. |
| Repo visibility | **Private** until the employment-contract check is cleared. | IP/side-project clause. |

---

## 3. The task (Part A)

**"Deck-to-reader transfer":** a plate starts at a randomized pose in a pickup zone on the
deck (±3 cm in x/y, ±15° yaw). The arm picks it and places it into the plate-reader nest,
releases, and retracts to home.

- **Success** = plate inside the reader nest (center within 1 cm, yaw within 5°), gripper
  open, plate not touching the gripper, arm within 5 cm of home pose, within 20 s.
- **Episode length:** ≤ 20 s (≤ 600 steps at 30 Hz).
- Randomization seeds: training seeds and a **held-out eval seed set** (fixed list of 50).

---

## 4. Repository layout

```
BenchPilot/
├── CLAUDE.md                  # instructions for Claude Code
├── README.md                  # public-facing (written at the end of each part)
├── NOTES.md                   # decisions, bugs, fixes (running log)
├── docs/
│   ├── PLAN.md                # this file
│   ├── HANDOFF_STATUS.md      # current state, next step
│   └── specs/                 # one short spec per milestone (A1.md, A2.md, ...)
├── assets/
│   ├── scene.xml              # single source of truth (includes below)
│   ├── panda/                 # vendored menagerie Panda (+ widened fingers)
│   ├── labware/               # plate, nests, reader, incubator, hotel
│   └── cameras.xml            # camera definitions (front, wrist)
├── bench_pilot/               # Python package (Part A + shared)
│   ├── config.py              # rates, resolutions, names — imported everywhere
│   ├── env.py                 # gymnasium env: reset(seed), step(action), render
│   ├── ik.py                  # damped least-squares IK (hand-written)
│   ├── expert.py              # scripted pick-and-place expert
│   ├── teleop/                # keyboard (+ gamepad over UDP) teleop
│   ├── record.py              # writes LeRobotDataset v3.0
│   ├── evaluate.py            # custom eval loop (fixed seeds → success rate, videos)
│   └── experiment/            # condition matrix, launch scripts, result tables
├── cloud/                     # EC2 user-data, launch/terminate scripts, S3 sync
├── ros2_ws/src/               # Part B packages (created in January)
│   ├── bench_pilot_description/
│   ├── bench_pilot_bringup/
│   ├── bench_pilot_skills/        # C++ node(s): pick/place skills, station servers
│   ├── bench_pilot_bt/            # BehaviorTree.CPP trees + nodes
│   ├── bench_pilot_policy/        # Python node: learned policy → forward_position_controller
│   ├── bench_pilot_api/           # FastAPI REST
│   └── bench_pilot_mcp/           # MCP server + protocol validator
├── controls/                  # Part C: PID + OSC/impedance, plots
└── tests/
```

---

## 5. Part A — Robot learning (December, laptop + AWS)

### Milestones

| ID | Milestone | Done when | Est. hrs |
|---|---|---|---|
| **A0** | **Manual setup (Ravi, not Claude Code)** — see §8 | WSL2 Ubuntu 24.04 running, repo cloned in `~/BenchPilot`, AWS quotas requested | 2–3 |
| **A1** | Environment + **rendering benchmark** | `scripts/bench_render.py` renders 240×320 frames from MuJoCo in WSL2; FPS reported for EGL / GLFW-WSLg / OSMesa; decision logged | 3–5 |
| **A2** | Scene | `assets/scene.xml` loads; Panda + widened gripper + plate + deck + reader + incubator + hotel; `front` camera image looks right; plate physics stable (no jitter, can be grasped) | 4–6 |
| **A3** | Env + scripted expert + recorder | `env.py` (reset(seed)/step); `expert.py` succeeds ≥ 95% over 100 seeds; `record.py` writes a valid LeRobotDataset v3.0 that `LeRobotDataset(...)` loads | 6–9 |
| **A4** | Training pipeline on EC2 | ACT trained on ~100 scripted demos on g6.xlarge; checkpoint synced to S3; `evaluate.py` reports success on the 50 held-out seeds; eval videos saved | 4–6 |
| **A5** | Teleop | Keyboard Cartesian teleop at 30 Hz; record/discard/redo episode keys; 50 human demos recorded (~2–3 h of driving) | 5–8 |
| **A6** | Experiment | Condition matrix trained and evaluated (below); results table + plot in `experiment/results/` | 5–8 (+ GPU wall-clock) |
| **A7** | ROS smoke test | `mujoco_ros2_control` loads `assets/scene.xml`; one joint moves via ros2_control; camera topic visible in Foxglove | 1–2 |

### Experiment matrix (A6)

| Condition | ACT | Diffusion Policy |
|---|---|---|
| human-25 | ✅ | |
| scripted-25 | ✅ | |
| human-50 | ✅ | ✅ |
| scripted-50 | ✅ | ✅ |
| mixed 25+25 | ✅ | |
| mixed 50+50 | ✅ | ✅ |
| scripted-full (~300) | ✅ | |

- Evaluation: same 50 held-out seeds per condition, success rate + mean time to success;
  scripted expert as the baseline row.
- Second training seed only if time allows (ACT human-50 / scripted-50 first).
- **Cut order if behind:** A7 → second seed → mixed 50+50. **Never cut** ACT on the four
  matched-count conditions (human/scripted × 25/50).

### December calendar

| Dates | Work |
|---|---|
| Sun Dec 6 | A0 manual setup; AWS quota requests; contract check started |
| Dec 7–13 | A1, A2, A3 |
| Dec 14–17 | A4 (training pipeline proven on scripted data); A5 teleop built |
| Dec 18–20 | Record 50 human demos; launch A6 training runs (up to 4 Spot instances in parallel) |
| Dec 21–27 | A6 runs + evaluation + results table; A7 if time |
| Dec 28 | Write Part A section of README + NOTES; HF dataset card drafted (not published until contract check) |
| **Dec 29–30** | **Cloud cleanup** (see §8) — download everything, terminate all instances, delete volumes/snapshots/buckets |

Realistic December load: ~34–55 hrs vs ~30–35 available → keep the cut order in mind.

---

## 6. Part B — Lab cell system (January → mid-February, laptop only)

| ID | Milestone | Done when | Est. hrs |
|---|---|---|---|
| **B1** | Scene under ros2_control | `bench_pilot_bringup` launches MuJoCo via `mujoco_ros2_control` with `joint_trajectory_controller` + `forward_position_controller` (inactive) + gripper controller | 3–5 |
| **B2** | MoveIt pick-place | MoveIt 2 config for the Panda; scripted pick/place of a plate between stations via a C++ skill node | 8–10 |
| **B3** | Protocol via behavior tree | BehaviorTree.CPP v4 runs "hotel → reader → incubator → hotel"; stations are ROS 2 action servers (≥ 1 in C++) with occupancy/door/busy state | 6–8 |
| **B4** | Error injection + recovery | Injectable faults: failed grasp, missing plate, occupied station, planning failure → retry / re-plan / safe stop; clear status messages | 5–7 |
| **B5** | Controller switching | BT pick node can use the **learned policy**: Python node runs the Part A checkpoint and publishes to `forward_position_controller`; switch via `controller_manager` `switch_controller`; policy-vs-scripted pick comparison | 5–7 |
| **B6** | REST + MCP + metrics | FastAPI: submit protocol JSON, get status/metrics. MCP server tools: `list_stations`, `submit_protocol`, `get_status`, `get_metrics`. LLM turns plain English into protocol JSON; **deterministic validator** checks stations, capacities, durations, ordering before anything moves. Metrics: cycle time, success rate, recovery counts | 5–8 |

---

## 7. Part C — Controls deep-dive (January, in parallel, ~8–12 hrs)

- In plain MuJoCo Python (no ROS), **written mostly by hand**:
  - C1: joint-space PID (with gravity compensation) tracking a trajectory.
  - C2: operational-space / impedance control of the end effector.
- Compare tracking error and contact force while placing a plate into a nest; plots +
  short write-up in `controls/README.md`. Claude Code may review and help debug, but Ravi
  writes the core control laws.

---

## 8. Manual steps (Ravi — Claude Code cannot do these)

**Windows side**
- `C:\Users\<you>\.wslconfig`: `memory=10GB`, `swap=8GB`, `processors=<cores-2>`; `wsl --shutdown`.
- Install WSL2 Ubuntu 24.04; install VS Code + WSL extension; Foxglove desktop; OBS.
- NVIDIA Windows driver up to date (no driver inside Ubuntu).

**AWS (today)**
- Service Quotas → request **16 vCPUs** for BOTH "Running On-Demand G and VT instances"
  and "All G and VT Spot Instance Requests" (region: us-west-2 or us-east-1; pick one and
  stick to it).
- Budgets alerts at 25/50/80% of credits.
- Billing → Credits → check "Applicable Products" (EC2, S3; Marketplace is NOT covered).
- `aws login` for CLI credentials; never paste keys into chat or commit them.

**Contract**
- Read the FS Studio IP / side-project / confidentiality clauses before making the repo
  public, publishing the HF dataset, or posting on LinkedIn.

**Cleanup (Dec 29–30)**
- Download datasets, checkpoints, eval videos to the laptop.
- Terminate all instances; delete EBS volumes, snapshots, AMIs, S3 buckets.
- Verify Billing shows nothing running. Credit expiry may be Dec 31 UTC.

---

## 9. Deliverables

- GitHub repo (public after contract check), README with architecture diagram, failure
  cases, metrics, the human-vs-scripted results, the MCP "AI proposes, code verifies"
  design, and "what I'd change for real hardware".
- 60–90 s demo video (OBS).
- Hugging Face dataset page (after contract check).
- NOTES.md kept throughout (feeds README and interview talking points).
- One LinkedIn post per part (after contract check).

---

## 10. Resume angles (pick per job posting)

- **Controls / lab automation:** Part B orchestration, error recovery, controller switching + Part C.
- **Robot learning / data / teleop:** Part A pipeline, dataset, fair data-quality experiment, AWS training.
- **Agentic AI in robotics:** MCP layer, validator, LLM → protocol.
- **Simulation:** MuJoCo scene, ros2_control bridge, contact tuning, headless CI.
