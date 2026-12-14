# HANDOFF_STATUS — BenchPilot

_Last updated: 2026-12-13_

## Current phase
Part A — Robot learning (December). **A0, A1, A2 are done. A3 is IN PROGRESS, NOT
CLEARED** — `ik.py`/`env.py`/`expert.py` all built and tested, but the scripted
expert is only at 52% success (CLAUDE.md requires >=95% before `record.py` is used
for real data) — see `NOTES.md`'s A3 section for the full debugging story and
what's understood about the remaining gap. `record.py` has not been built yet,
deliberately — nothing valid to record until the expert clears the bar. Note:
`PLAN.md`/`HANDOFF_STATUS.md` now live under `docs/` and `A1.md`/`A2.md`/`A3.md`
under `docs/specs/`, matching `PLAN.md` §4's layout (they were at repo root through
2026-12-12).

## A3 in progress, not cleared (2026-12-13)
- **Built:** `bench_pilot/ik.py` (damped least-squares IK), `bench_pilot/env.py`
  (Gymnasium `reset`/`step`), `bench_pilot/expert.py` (scripted pick-and-place),
  `scripts/eval_expert.py` (gate-check). 6 new tests (`test_ik.py`, `test_env.py`)
  pass, 13/13 total.
- **Result: 52/100 (52%) on `EXPERT_TRAIN_SEEDS`** — short of the >=95% gate. Found
  and fixed 4 real bugs along the way (A2's deck nest walls conflicting with
  randomized-yaw grasps, actuator gravity-sag needing Cartesian correction,
  continuous correction jitter shaking a marginal grip loose, big one-shot moves
  needing staging) — full writeup with what was tried/reverted in `NOTES.md`.
- **Next step is a fresh investigation, not more parameter tuning**: ~40 of the ~48
  failures are close misses (1.2-2.3cm vs 1cm tolerance, everything else clean);
  ~8 are genuine drops/large misses that may share a common cause (extreme yaw near
  +/-15deg, or an awkward IK solution branch) worth investigating individually.
- Timeline note: A3 was the last item in the original Dec 7-13 window; it's carrying
  over past that window given this result.

## A2 done (2026-12-13)
- **Vendored** `franka_emika_panda` from `google-deepmind/mujoco_menagerie` (sparse
  checkout, not the whole repo) into `assets/panda/`. Widened the gripper fingers
  (`0 0.04` -> `0 0.046` joint range, 80mm -> 92mm total opening) and updated the
  actuator's gain mapping + `home` keyframe to match. Added a `wrist` camera to the
  `hand` body.
- **Built** `assets/labware/plate.xml` (SBS plate, 127.76x85.48x14.4mm, ~50g) and
  `assets/labware/stations.xml` (deck, reader, incubator, hotel — each a platform with
  a 4-wall nest sized to the plate + 10mm clearance). `assets/cameras.xml` for the
  `front` camera. `assets/scene.xml` ties it all together.
- **Hit and fixed two real bugs**, both logged in detail in `NOTES.md`: (1) a
  `<compiler meshdir>` inside an `<include>`d file is silently ignored by MuJoCo —
  fixed by flattening the mesh files to sit beside `panda.xml` instead of in a
  subfolder; (2) forgetting `mujoco.mj_forward()` after `mj_resetDataKeyframe()` left
  camera/body world poses at zero, silently rendering a degenerate view instead of
  erroring.
- **Validated**: scene loads; plate dropped from z=0.15 settles at z=0.0572 (matches
  the predicted deck-top + half-plate-thickness almost exactly) with zero jitter;
  `front` camera frames the robot and all four stations correctly (visually checked).
  Grasp check (`scripts/grasp_check.py`): first attempt failed (plate free-fell faster
  than a 1s gripper-close ramp, landed on the floor) — fixed by closing over 0.1s
  instead; second attempt succeeded, plate held stable at z~0.50 with ~0.0007 m/s
  final velocity and 16 sustained contacts, confirmed visually with a zoomed render.
- **Big finding: re-checked rendering FPS on the real scene (A1's caveat) — it dropped
  hard.** A1's single-box benchmark hit 57-63 FPS; the real scene (Panda's ~67 mesh
  pieces) only reaches **~7.6 FPS** on egl/glfw alike, and only ~19.4 FPS even with all
  visual meshes hidden (collision-only). GPU utilization stayed ~10% throughout —
  confirmed this is WSL2 GPU-passthrough per-draw-call overhead, not a GPU compute
  limit, and not something fixable quickly. Physics alone (`mj_step`, no rendering)
  runs at ~78,000 FPS, so this doesn't slow down A3's actual expert-development loop —
  only image capture. **Decision (per A1's own <30 FPS rule, confirmed with Ravi):**
  `RECORD_IMAGES_LOCALLY = False` in `config.py`. A3 records state+actions locally at
  full speed; rendering dataset images becomes a separate replay pass — added as an
  explicit A3 task.
- **Known rough edge, not blocking:** `wrist` camera clips through the hand's own
  geometry at its current offset — cosmetic, since `front` is the required camera.
- `tests/test_scene.py` (3 tests, pure-physics, no GL context needed — stays
  headless-safe) + existing `test_config.py` (now 4 tests) all pass. Committed.

## A1 done (2026-12-13)
- **Repo skeleton** built per `PLAN.md` §4: `docs/specs/`, `assets/{panda,labware}`,
  `bench_pilot/{teleop,experiment}`, `cloud/`, `ros2_ws/src/`, `controls/`, `tests/`,
  `outputs/bench_render/`. `.gitignore`, `NOTES.md` created.
- **Python env**: `uv` venv, Python 3.12.3, `lerobot[training]==0.6.1` (pulls torch
  2.11.0), `mujoco` 4.1.0, `gymnasium`, `opencv-python-headless`, `pytest`. Frozen to
  `requirements.lock`. Needed `sudo apt install libosmesa6-dev libglfw3` (Ravi ran
  this — WSL2 ships EGL but not OSMesa/GLFW's system libs).
- **`bench_pilot/config.py`** created with the locked rates/sizes/seeds, plus the A1
  rendering-backend decision.
- **`scripts/check_env.py`** and **`scripts/bench_render.py`** written and run.
  Rendering result: EGL 57.2 FPS, GLFW 62.8 FPS, OSMesa 59.2 FPS (300 frames, 240x320,
  minimal box-on-plane scene). **Decision: `RENDER_BACKEND = "glfw"`** (clears the
  >=60 FPS bar, so recording happens on the laptop, `wrist` camera stays a live option
  for A2) — `HEADLESS_RENDER_BACKEND = "egl"` also set for pytest/CI since glfw needs
  a display and EGL doesn't. Full writeup in `NOTES.md`.
- **Known issue, not blocking:** `torch.cuda.is_available()` is `False` locally — torch
  resolved to a cu130 build but the Windows driver (566.07) only supports up to CUDA
  12.7. Doesn't affect MuJoCo rendering (EGL talks to the driver directly) or A4
  (trains on EC2). Will need a torch reinstall (cu121/cu124/cu126 build) before running
  a trained policy locally for inference/eval. Logged in `NOTES.md`.
- **Caveat carried into A2:** the FPS numbers above are from a single-box scene, not
  the real one. Re-check rendering speed once A2's full scene (robot + stations) is
  built, in case the margin above 60 FPS isn't enough once more geometry is in view.
- `tests/test_config.py` (3 tests) passes; committed.

## Read this first if you're a new Claude Code session
This session is almost certainly starting inside `~/BenchPilot` on the **`Ubuntu-24.04`**
WSL distro, opened via VS Code Remote-WSL. That's correct — read on for why, and for one
important caveat before you run `wsl --shutdown`.

## Done today (2026-12-07 → 2026-12-08)
- **Walked Ravi through the whole plan** (`PLAN.md`) in plain language — what Part A/B/C
  each are, why MuJoCo/ROS2/LeRobot/MCP were chosen, where the real risk is (Part B is
  underspecified relative to its complexity; WSL2 rendering FPS is an open question A1
  will answer). No plan changes came out of this, just shared understanding.
- **Found and fixed a foundation mismatch:** the original WSL setup was `Ubuntu-22.04`
  at `~/projects/BenchPilot`, but `PLAN.md`/`CLAUDE.md` lock in **Ubuntu 24.04** (required
  for ROS 2 Jazzy + native Python 3.12) and a repo path of `~/BenchPilot`. Rather than
  upgrade the existing distro in place (it's Ravi's general dev box — also runs
  ClickHouse, AgentGuard, pygoat, sqlmesh, pyenv — upgrading risked breaking unrelated
  things), installed a **new, dedicated `Ubuntu-24.04` distro**.
- Set up `Ubuntu-24.04`: created user `ravik`, cloned the repo fresh from
  `https://github.com/ravi-p-k-1/BenchPilot.git` into `~/BenchPilot` (a real `git clone`,
  `origin` tracking `main`/`origin/main` — not just a folder), installed
  `git`, `build-essential`, `ffmpeg`, `curl`, `unzip`, AWS CLI v2.
- Renamed the local folder from an initial `~/bench-pilot` to **`~/BenchPilot`** (to match
  the GitHub repo name exactly, per Ravi's request) and updated the 5 references across
  `CLAUDE.md`, `PLAN.md` (×2), `A1.md`, `HANDOFF_STATUS.md` (×2) accordingly. Verified no
  stray `bench-pilot` references remain (the `bench_pilot` Python package name, with an
  underscore, is unrelated and untouched).
- **AWS CLI configured and verified** inside `Ubuntu-24.04` (not the old 22.04, and not
  just the Windows host) — `aws sts get-caller-identity` returns account `326204937163`,
  IAM user `agentguard-dev`, region **us-east-1**.
- Checked the pasted AWS credits "Applicable Products" list against what Part A actually
  needs: **Amazon EC2 and S3 are both covered.** EBS isn't a separate line item but is
  very likely bundled under the EC2 service code — worth a one-time Cost Explorer check
  after the first instance runs in A4, not blocking before then.
- Sudo on `Ubuntu-24.04`: briefly set up passwordless (`NOPASSWD:ALL`) during setup, then
  **removed at Ravi's explicit request** once he set a real login password via
  `sudo passwd ravik` — sudo now requires that password, same as a normal install.
- Surveyed `Ubuntu-22.04` for cleanup: disk space is not a concern anywhere (22.04 uses
  14.78 GB on disk, 24.04 uses 3.2 GB — both tiny relative to free space). The only
  BenchPilot-relevant item there is `~/projects/BenchPilot`, now fully redundant since
  `~/BenchPilot` on 24.04 has the same content/history. **Not yet deleted** — recommended
  to Ravi, awaiting his go-ahead. Everything else on 22.04 (ClickHouse, AgentGuard,
  pygoat, sqlmesh, `.pyenv`, VS Code server cache) belongs to other projects/tooling —
  explicitly out of scope, don't touch without being asked.

## Done since (2026-12-09 → 2026-12-12)
- **Deleted the redundant old `~/projects/BenchPilot` on `Ubuntu-22.04`.** Checked first:
  only one commit (`Initial commit`, README only) on `main`, branch up to date with
  `origin/main`, no unpushed work; the four untracked files there (`A1.md`, `CLAUDE.md`,
  `HANDOFF_STATUS.md`, `PLAN.md`) were identical copies already present in the real
  `~/BenchPilot` on `Ubuntu-24.04`. Safe delete, done. `Ubuntu-22.04`'s `~/projects/` now
  only has the unrelated `AgentGuard`, `pygoat`, `sqlmesh`.
- **AWS credits "Applicable Products" list re-confirmed with the full, official list**
  (not just the earlier paraphrase): **Amazon Elastic Compute Cloud**, **Amazon Simple
  Storage Service**, and **AWS Budgets** are all explicitly covered — this clears the
  billing risk for A4 (EC2 GPU training + S3 checkpoint sync) and for setting up the
  still-open budget alerts. No separate EBS line item (consistent with the earlier
  finding — very likely bundled under the EC2 service code, still worth a one-time Cost
  Explorer check after the first EC2 instance runs in A4). No Marketplace, as expected.
  Note: AWS Service Quota increase requests aren't a billable service and don't appear
  on this list either way — that's still just a console action to submit.
- **AWS Service Quota request submitted and resolved (partially).** Requested 16 vCPUs
  for both "Running On-Demand G and VT instances" and "All G and VT Spot Instance
  Requests" (region us-east-1); AWS auto-approved only **8 vCPUs for both** (the common
  auto-approval ceiling for a new/light-usage account — above that needs manual review,
  often with a written justification, taking 1-3 business days). **Not a blocker for
  A1-A5** (those only ever need one `g6.xlarge` = 4 vCPUs at a time). It only affects
  **A6** (experiment matrix), where PLAN.md calls for up to 4 Spot instances in
  parallel — with an 8-vCPU cap that becomes 2 instances in parallel instead of 4 (same
  total compute, run in two waves, longer wall-clock only). Decision: move on for now;
  resubmit a 16-vCPU request around Dec 15-17 (ahead of A6's Dec 18-27 window) with a
  use-case justification if full 4-way parallelism is still wanted.
- **Budget alerts resolved by reuse, not a new budget.** BenchPilot and the existing
  AgentGuard project share one AWS account (root-created, IAM user `agentguard-dev` used
  by both). Checked the existing AgentGuard AWS Budget: **"Included filter: none"** —
  it's unfiltered, so it already tracks whole-account spend and automatically covers
  BenchPilot too (AWS Budgets are account-wide unless scoped by tag/service/linked
  account, which this one isn't). Verified sizing: budget amount **$90** vs. real total
  credit balance **$100** — intentional buffer, not an error (the 90%-of-budget alert
  fires at $81 spent = 81% of true credits, leaving ~19% headroom). Alert thresholds are
  25/50/75/90% of budget (close enough to the documented 25/50/80% target; left as-is).
  **Decision: no separate BenchPilot budget created.** Optional follow-up, not required
  for A0: tag BenchPilot's AWS resources (e.g. `Project=BenchPilot`) and activate as a
  cost allocation tag before A4, to get per-project cost visibility in Cost Explorer
  later (useful for the portfolio write-up), without affecting the alert/budget setup.

## Important caveat for whoever runs `.wslconfig` / `wsl --shutdown`
`wsl --shutdown` stops **every** WSL distro at once, not just one — including whichever
distro is currently hosting *your own* terminal. The previous session couldn't run it
because it was itself inside a VS Code Remote-WSL connection to `Ubuntu-22.04`. **The same
problem applies even inside this `Ubuntu-24.04` session if it's also opened via VS Code
Remote-WSL** — running `wsl --shutdown` from its integrated terminal will disconnect this
very session too. The only fully safe way to run it is from a genuinely native Windows
terminal (plain Windows Terminal/PowerShell/cmd, not remoted into any WSL distro). Flag
this to Ravi before running it so he's not caught off guard by the disconnect.

## Not yet done
A0 is now **fully closed** — see below. One item remains open but is explicitly
deferred, not blocking:
- **IAM permissions**: the `agentguard-dev` identity lacks `servicequotas:*` (confirmed —
  `ListServiceQuotas` call was denied) and likely lacks `ec2:*`/`s3:*`. Not a blocker for
  A1-A3, but **must be resolved before A4** (the `cloud/` launch scripts need real EC2/S3
  permissions on whatever identity runs them).
- **Contract check**: still not cleared. Repo visibility: Ravi explicitly chose to leave
  it **public** for now despite `PLAN.md`'s locked "private until cleared" decision —
  his call, informed by the fact that only `README.md` is actually committed/pushed so
  far (nothing from `PLAN.md`/`CLAUDE.md`/etc. is exposed, since none of it is in git yet).

## A0 closed (2026-12-12)
- **`.wslconfig` created and verified.** `C:\Users\Ravi Kakadia\.wslconfig` set to
  `memory=10GB`, `swap=8GB`, `processors=14` (host is an AMD Ryzen 7 5800HS: 8 physical
  cores / 16 logical processors, so `processors=<logical-2>`). Applied via
  `wsl --shutdown` from a native terminal. Verified from inside `Ubuntu-24.04`:
  `nproc` → 14, `free -h` → ~9.7Gi total mem, 8Gi swap. Matches exactly.

## Next step
**Resume A3 with a fresh investigation into the expert's placement precision** —
not more parameter tuning on the approach already tried (see `NOTES.md`'s A3
section: discrete staged waypoints + a single tuned mid-phase correction, currently
52/100; a smoother interpolated-trajectory redesign was tried and measured worse).
Leads worth checking first: the ~8 outlier seeds (large misses, possibly sharing a
cause like extreme yaw near the randomization limit) individually; whether the
touchdown contact/slide event itself (where the plate meets the platform mid-descent)
can be controlled more directly. Only once the expert clears >=95% should
`record.py` (LeRobotDataset v3.0 writer) get built — per A2's rendering finding, its
design needs to account for `RECORD_IMAGES_LOCALLY = False` (record state+actions
locally, defer image rendering to a replay pass). Timeline is now behind the
original Dec 7-13 window for A3, see `docs/PLAN.md` §5. Quota follow-up (16 vCPUs
for A6) is deferred to ~Dec 15-17, not blocking A1-A5.

## Open questions
- ~~AWS region~~ → resolved: **us-east-1**.
- ~~Rendering backend result in WSL2~~ → A1's single-box benchmark showed glfw at 62.8
  FPS, but A2's re-check on the real scene found only ~7.6 FPS (WSL2 GPU-passthrough
  per-draw-call overhead, not fixable quickly) — see A2 done section above for the full
  finding. Resolved as: record state+actions locally, render images in a separate
  replay pass (new A3 task).
- Contract check status: not cleared yet → repo stays public for now (Ravi's explicit
  call, see above).
- `docs/PLAN.md`/`CLAUDE.md`/`docs/specs/A1.md`/this file are all still **untracked in
  git** — only `README.md` was committed as of 2026-12-12; A1's commit (2026-12-13)
  will add the rest. Nothing has been
  committed without Ravi explicitly asking so far.
