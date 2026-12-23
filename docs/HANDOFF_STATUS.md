# HANDOFF_STATUS — BenchPilot

_Last updated: 2026-12-22_

## RESUME HERE NEXT SESSION
**A5 is now FULLY done, including the real deliverable**: Ravi collected and
confirmed **50/50 real human demonstration episodes** (not just a tool-works check)
-- `data/deck_to_reader_human/`, 50 episodes, 22,742 frames, verified reloadable
with correct schema. Quality checked directly from the data (not assumed): episode
lengths show a real learning curve (497.9 frames avg for episodes 0-9, settling to
~430 avg by episodes 20-49), all comfortably under the 600-step cap, gripper
behavior confirmed clean/manual (no automatic anything) via spot-checks across
three separate sessions. **Next real milestone is A6** (the experiment matrix) --
no spec drafted yet, draft one and get Ravi's OK before building, per usual
workflow. Open questions to resolve as part of that: how to get the rest of the
scripted data A6 needs at scale (current scripted data is only 20 image-included
episodes from A4's proof run; A6 wants scripted-25/50/full(~300)), and whether
EC2-side rendering is worth checking for that given local image-recording runs at
only ~96s/episode. Also still pending (Ravi's own action): resubmitting the AWS
Service Quota increase (16 vCPUs, for A6 parallelism) -- see the dedicated section
below for exact steps, not yet done as of this update.

## Current phase
Part A — Robot learning (December). **A0, A1, A2, A3 are done** (as of 2026-12-19).
`ik.py`/`env.py`/`expert.py`/`record.py` all built and tested; `scripts/eval_expert.py`
confirms 95/100 (reproducible/deterministic); `record.py` writes a valid LeRobotDataset
v3.0 that reloads correctly (verified both via `tests/test_record.py` and a real
20-episode CLI run — 10,100 frames, fps=30, correct feature shapes). **Caveat carried
forward: the expert's 95/100 is exactly at the gate threshold with zero margin** — 2
known-but-unfixed issues (push corner-wedging, grip loss from actuator ringing on a few
marginal grasps) still account for the remaining ~5 failures; not re-investigated this
session, just not re-blocking `record.py` since it only records successful episodes.
A3's deliverable 6 (replay/render pass for images) is **no longer deferred — it turned
out to be required, not optional polish** (see A4 section below): `record.py` now
supports `--with-images`. **A4's first real training run succeeded end-to-end**
(2026-12-21): ACT trained for real (3000 steps, loss 0.806) on a 20-episode
image-included dataset on a real `g6.xlarge` Spot instance; checkpoint downloaded
locally to `checkpoints/act_scripted_20/003000/`; instance terminated, zero residual
resources. **`bench_pilot/evaluate.py` is built and smoke-tested — A4 is fully
closed.** 5-seed smoke eval: 0/5 success (expected -- this checkpoint was never
meant to perform well), 2 eval videos saved and verified. The real open question
now is a NEW decision, not part of A4: whether to record the full dataset (100+
episodes) and retrain for a checkpoint actually worth evaluating at full scale.
Note:
`PLAN.md`/`HANDOFF_STATUS.md` live under `docs/` and `A1.md`/`A2.md`/`A3.md` under
`docs/specs/`, matching `PLAN.md` §4's layout.

**Timeline note (2026-12-19):** per `PLAN.md` §5's December calendar, A3 should have
closed by Dec 13 and A4+A5 by Dec 17 — we're closing A3 today, ~6 days behind, and
A4/A5 haven't started. `PLAN.md`'s own cut order if behind: drop A7 (ROS smoke test)
first, then the second training seed, then mixed-50+50 — never cut ACT on the four
matched human/scripted x 25/50 conditions (the core comparison the project is about).
Also still open: the AWS Service Quota resubmit (16 vCPUs for A6 parallelism; only 8
got auto-approved) was recommended for ~Dec 15-17 and hasn't been done — worth doing
soon given A6's Dec 21-27 window, since quota requests have multi-day lead time. The
employer contract check also remains uncleared (gates public repo/README/HF/LinkedIn
at the Dec 28 step, not any of the technical work).

## A3: record.py built, A3 fully closed (2026-12-19)
Built `bench_pilot/record.py` (LeRobotDataset v3.0 writer) and `tests/test_record.py`
(reload smoke test) — the last outstanding A3 deliverable. Also fixed a stale docstring
in `expert.py` that still claimed 52/100 / not cleared, left over from before the
80%->95% tuning session below. Full LeRobot API details (feature-dict format,
add_frame/save_episode/clear_episode_buffer/finalize contract) and design decisions
(only successful episodes recorded; seeds start at 100, distinct from
EXPERT_TRAIN_SEEDS and EVAL_SEEDS; state/action frame-pairing convention) are in
`NOTES.md`. All 14 tests pass (13 prior + 1 new).

## A3: expert clears the 95% gate -- 80% -> 95% (2026-12-14, continued)
Picked the "7 large-miss" investigation back up. The earlier "more settle time
regressed everything" finding turned out to be built on an indexing bug in the
sweep script (tested `PHASES[9]` thinking it was `descend_reader_60`; that's
actually `above_reader`, index 10). Redone correctly, the result reversed: shorter
dwell time at `descend_reader_60`/`descend_reader_30` (pure pass-through waypoints,
nothing depends on precisely where the arm is mid-transit) is BETTER, not worse --
30 steps gave 80/100, 12 steps gave 93/100, 50 steps gave 47/100. Confirmed this is
specific to waypoint-only phases, not universal (`descend_to_reader`, the actual
placement-precision phase, needs its long dwell -- shortening it regressed hard).
Also reclaimed 25 steps of budget that had been left unused on `push_move` from an
earlier experiment. A joint grid search over both phases' budgets (8-14 each) found
`(8, 8)` -> **95/100**, confirmed reproducible (deterministic, reran twice).
**This is exactly at the 95% threshold, not a comfortable margin** -- the 2 known
open issues below (corner-wedging push, grip-ringing on marginal grasps) still
explain the remaining ~5 failures. Full story, including the specific numbers from
each sweep, in `NOTES.md`.

## A3 reactive push-correction: 52% -> 80% (2026-12-14)
Implemented the push-correction lead flagged in the research follow-up below (Ravi
gave explicit blanket permission to go past the normal Part C boundary for the rest
of this work, given time pressure). After `retract` (hand clear of the plate), reads
the plate's real resting position; if it missed tolerance by 0.7-4cm, plans a
near-closed-gripper push to nudge it the rest of the way (skips entirely — true
no-op — if already close enough, or if the miss is large enough that a rigid push
isn't the right tool). Found and fixed 3 real bugs along the way (wrong height
reference, gripper fingers colliding with each other when driven fully closed with
nothing between them, push clearance occasionally landing in the reader nest's
corner) — full details with what was tried and reverted in `NOTES.md`.
**Remaining 20 failures**: 13 near-misses (1.2-2.3cm, mostly an unresolved
corner-wedging case) and 7 large misses (7.6-19cm, confirmed pre-existing
drop/bad-grasp failures the push correctly skips, unrelated to the push mechanism
itself — a separate problem for a future session).

**Investigated the 7 large misses further** (same session): all 7 lose their grip
at the identical phase and step count (`descend_reader_30`, step 345) — a
systematic cause, not random. Ruled out one hypothesis (the mid-phase correction
jolting things mid-transit) by adding a convergence guard and confirming the
failure trace is bit-for-bit identical with or without it — kept the guard anyway
since it's strictly safer. Actual mechanism: ordinary PD-actuator ringing after a
long descent dislodges an already-marginal grip for these 7 specifically. Giving
the prior phase more settle time fixed 3/7 but crowded the episode step budget
and regressed the full run to 47/100 — reverted. Still an open follow-up.

## A3 research follow-up (2026-12-14)
Still at **52/100**, unchanged. Spent a session on research + one substantial
attempt: confirmed the gravity-sag diagnosis against MuJoCo's own source, found a
promising untried lead (reactive push-correction after placement, from a specific
paper, needs conditional phase logic not yet built), and — with Ravi's explicit
one-off OK to go past the normal Part C boundary given time pressure — implemented
real gravity compensation feedforward in `env.py`. It worked exactly as intended in
isolation (tracking error that used to plateau at ~0.037 now converges to ~0), but
made the full pipeline WORSE (3-11/100 across retuning attempts) through some
interaction with the grasp/touchdown physics that wasn't tracked down. **Reverted
in full** — `env.py`/`expert.py` are back to the exact 52/100 config, nothing
committed from this attempt. Full writeup in `NOTES.md`. Recommend the reactive
push-correction lead next, as a session of its own rather than a quick add-on.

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
  just the Windows host) — `aws sts get-caller-identity` returns a valid account and
  IAM user (details kept out of this repo on purpose — see `.gitignore`'s
  `cloud/iam/` entry), region **us-east-1**.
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
  AgentGuard project share one AWS account (root-created, same IAM user used by both —
  name kept out of this repo, see `.gitignore`'s `cloud/iam/` entry). Checked the
  existing AgentGuard AWS Budget: **"Included filter: none"** —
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
- **IAM permissions**: the CLI identity lacks `servicequotas:*` (confirmed —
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

## A4: spec drafted, IAM blocker confirmed + least-privilege fix drafted (2026-12-19)
`docs/specs/A4.md` drafted and reviewed with Ravi (he chose: fix IAM first, before
building `cloud/` scripts). Confirmed directly (not from old notes) that the CLI
identity still has zero EC2/S3 permissions. Drafted a least-privilege policy set in
`cloud/iam/` (two IAM policies + a role trust policy + a README with exact console
steps) rather than just granting broad `ec2:*`/`s3:*` — full rationale in `NOTES.md`.
**`cloud/iam/` is gitignored on purpose** (2026-12-19) — the policy JSON embeds the
real AWS account ID in resource ARNs/bucket names; no reason to publish that even
though IAM policies themselves aren't credentials. Files still exist locally for Ravi
to apply by hand. **Waiting on Ravi** to apply these in the AWS console (~5 min,
steps in `cloud/iam/README.md`) before `cloud/launch_training_instance.sh` /
`terminate_training_instance.sh` get built and tested against the real account.

## A4: IAM applied and verified; cloud/ scripts written, NOT launched (2026-12-19)
Ravi applied `cloud/iam/README.md`'s steps (fixed one invalid condition key along
the way -- `ec2:RequestTag/Project` doesn't exist, needed the global
`aws:RequestTag/Project` instead; `ec2:ResourceTag/Project` was already correct).
Verified clean: `describe-instances` returns an empty list, `s3 ls` on the bucket
returns empty, neither errors. Wrote `cloud/bootstrap.sh` (EC2 user-data: clones
repo, installs a Python 3.12 venv from `requirements.lock`, asserts CUDA is
visible), `cloud/launch_training_instance.sh` (one Spot `g6.xlarge`, a real AMI ID
looked up via `describe-images` -- Deep Learning AMI, PyTorch 2.11, Ubuntu 24.04),
and `cloud/terminate_training_instance.sh` (waits for confirmed `terminated` state,
not just API acceptance). All three `chmod +x`, pass `bash -n`. **Deliberately not
run yet** -- Ravi wants to hold off launching anything real, and has asked to be
told explicitly before any AWS resource is created/deleted going forward (saved to
memory, not just this session). Full detail in `NOTES.md`.

## A4: real launch/terminate test passed; 2 more IAM bugs found + fixed (2026-12-19)
Ravi asked to actually run the launch/terminate scripts for real (pre-approved
skipping a confirmation specifically before termination). Hit and fixed two more
real IAM issues, neither a typo like the earlier `RequestTag` one:
1. `ec2:RunInstances` on `Resource: "*"` still got denied on the
   `network-interface` resource -- `RunInstances` is authorized separately against
   every resource type a launch touches, and `ec2:InstanceType` doesn't exist in
   the request context for non-instance resource types, so that condition silently
   denied them. Fixed by splitting into two statements (one for the `instance`
   resource type carrying the real restrictions, one for the other resource types
   with no instance-type condition).
2. `AuthFailure.ServiceLinkedRoleCreationNotPermitted` -- first-ever Spot launch on
   this account needed the `AWSServiceRoleForEC2Spot` service-linked role
   auto-created, which `agentguard-dev` can't do. One-time account fix, not a
   recurring permission gap -- Ravi ran
   `aws iam create-service-linked-role --aws-service-name spot.amazonaws.com`
   himself via CloudShell rather than granting that permanently.

**Third attempt launched successfully**: real `g6.xlarge` Spot instance, reached
`running`. Polled console output ~5 min looking for bootstrap's completion marker --
got no output in that window (not necessarily a failure, console output can be slow
to populate), so terminated rather than let a billable GPU instance idle further,
since the actual goal (prove the pipeline works) was already met.
**Terminated cleanly, independently re-verified**: zero EBS volumes left anywhere in
the region, network interface + security group both auto-deleted per the launch
spec, no new security group created. One thing that looked like a residual but
isn't: the Spot request still shows `active`/`fulfilled` after termination -- normal
or `Type: "one-time"` requests, not a sign anything could relaunch. Total cost: a
`g6.xlarge` Spot instance for ~12-14 minutes, a few cents. Full detail in
`NOTES.md`.

## A4: bootstrap.sh verified via SSH; infra fully proven (2026-12-20)
Closed the one open item from the prior test. Needed an EC2 key pair for direct SSH
(console output never populated last time) -- hit two one-time setup snags along the
way, neither an IAM-policy bug: (1) EC2 key pairs are region-scoped (unlike IAM),
first one was created in the wrong region and correctly rejected
(`InvalidKeyPair.NotFound`) -- recreated in `us-east-1`; (2) the default VPC's
default security group only allows traffic between instances in the same security
group, not external SSH -- Ravi added a one-time inbound rule (port 22, source "My
IP") via the console, which `agentguard-dev` can't do itself (no
`ec2:AuthorizeSecurityGroupIngress` granted, deliberately).

With SSH working: launched (`i-0f58a43abd473f6b9`), ran
`ssh ubuntu@<ip> 'tail -n 60 /var/log/benchpilot-bootstrap.log'` directly, confirmed
the repo cloned, `requirements.lock` installed with the exact pinned
`torch==2.11.0`/`torchvision==0.26.0`, and the CUDA check passed:
**`CUDA OK: NVIDIA L4`**. `"[bootstrap] done"` marker present. Terminated
immediately after -- independently re-verified `terminated` state and zero residual
EBS volumes. Full detail in `NOTES.md`.

**A4's infrastructure is now fully proven end-to-end.** IAM, launch, bootstrap
(including the actual GPU being visible to torch), and terminate have all been
tested against the real account with nothing left behind. No more infra unknowns
before the real training run.

## A4: first real training run succeeds end-to-end (2026-12-21)
Hit a real architectural blocker, not a typo: ACT's `validate_features()` rejects a
state-only policy input (`observation.state` alone isn't enough -- requires an
image or an `environment_state` feature). Root cause is real, not just an API
quirk: the task randomizes the plate's position, so a joint-state-only policy has
no way to perceive the one thing that varies between episodes -- exactly why
`PLAN.md` always required the `front` camera. Extended `bench_pilot/record.py` with
`--with-images` (reruns the deterministic scripted expert with rendering on, rather
than writing a separate replay-from-saved-actions path) and recorded 20 episodes
with images (~31 min locally -- a deliberately small batch to de-risk cheaply before
committing to the full 100, which at the measured ~96s/episode rate would take
~2.5-2.7 hours; full/bigger datasets for A6 are a separate follow-up).

Two more real issues found training for real: (1) `lerobot-train` defaults to
`policy.push_to_hub=true`, requiring a `repo_id` -- fixed with
`--policy.push_to_hub=false` (also correctly avoids publishing to HF before the
contract check clears); (2) the 100k-step default would have taken ~18+ hours on
this tiny dataset -- caught after confirming real GPU steps were executing, stopped
it (hit and fixed a classic `pkill -f` self-matching bug), relaunched with explicit
`--steps=3000 --save_freq=1000`.

**Training completed successfully**: all 3000 steps, checkpoints at 1000/2000/3000,
final loss 0.806. A `terminate called without an active exception` after "End of
training" was already logged is a benign shutdown-time crash, not a failure -- the
checkpoint was already on disk. Synced to S3 (590.9 MiB) and downloaded locally to
`checkpoints/act_scripted_20/003000/`. Instance terminated, zero residual resources
independently reverified. Full detail in `NOTES.md`.

**Standing instructions tightened further this session**: Ravi now wants an
explicit ask-and-wait (not just a heads-up) before any AWS resource
create/delete, AND before starting any long-running task (training runs, long
batch/render jobs) regardless of whether AWS is involved -- both duration
estimates this session (training time, image-recording time) were wrong when
first given, which is exactly why.

## A4: evaluate.py built, smoke-tested, A4 CLOSED (2026-12-20)
Built `bench_pilot/evaluate.py`. One real fix: the checkpoint's saved pre/post-
processor pipelines have the training machine's `cuda` device baked into their
`device_processor` step -- loading on this CPU-only laptop needed an explicit
`preprocessor_overrides`/`postprocessor_overrides` device override, not just
`policy.to("cpu")`.

Per Ravi's tightened standing instruction, flagged the full 50-seed eval's real
cost (~95 min, same rendering bottleneck as recording) before running it. Ravi
then asked the better question: why run the FULL eval against a checkpoint we
already know isn't meant to perform well? Added `--num-seeds` to `evaluate.py` for
smoke checks, ran 5 seeds (~1 min): 0/5 success (expected), 2 videos saved
correctly, one sent to Ravi directly. Full detail in `NOTES.md`.

**A4 is fully closed.** Every deliverable in `docs/specs/A4.md` has run against
the real account at least once: IAM, launch/bootstrap/terminate, image-inclusive
recording, real training, real evaluation with video output.

## A5: teleop built, iterated on real feedback, not yet confirmed saving (2026-12-21)
Decided to move to A5 rather than immediately record A4's fuller dataset (that
decision -- full dataset + retrain, or EC2 rendering speed check -- is still open,
see below). Drafted `docs/specs/A5.md`, built `bench_pilot/teleop/keyboard_teleop.py`
reusing `solve_ik` and `record.py`'s dataset-writing API. Moved `down_facing_quat`
out of `expert.py` into `ik.py` (shared by both now) -- verified behavior-preserving
(expert still scores exactly 95/100 after the move).

Pre-checked with `scripts/teleop_window_check.py` first: confirmed WSLg displays an
interactive window and keyboard focus works correctly on Ravi's machine (a real
unknown -- everything rendered so far this project used MuJoCo's OFFSCREEN
renderer, never an actual on-screen window).

**Iterated through three real problems found only by Ravi actually driving it:**
1. Second session hit `FileExistsError` -- `LeRobotDataset.create()` refuses a path
   that already exists. Fixed: resume via `LeRobotDataset.resume()` if the root
   exists, matching that teleop (unlike `record.py`) is meant to run across many
   sessions, not one shot.
2. Consistent timeouts + "I forget the home position" -- there was zero feedback of
   any kind. Added a periodic status printout and roughly doubled the movement step
   size (old rate was tight against the fixed 600-step budget even in theory).
3. The rounded status numbers caused an actual false read (an 0.01m-displayed
   distance against a <0.01m threshold is ambiguous -- could be either side).
   Rewrote to show exact values + thresholds + explicit PASS/FAIL for all 5 success
   conditions, plus a ground-truth `SUCCESS:` line calling `env._check_success()`
   directly rather than a second copy of its logic.
4. Ravi's suggestion: pair Backspace (fail/discard) with an explicit start action --
   added an idle/active state; every episode now starts idle (nothing steps or
   records, clock not ticking) until Enter is pressed. Enter is contextual: starts
   when idle, attempts save when active (only actually saves if `env._check_success()`
   is genuinely true -- confirmed the automatic per-step success check still fires
   too, Enter is an additional manual check layered on top, not a replacement).

Two more real fixes same session, both from Ravi actually driving it further:
5. **Plate color** changed to yellow (`assets/labware/plate.xml`) -- the original
   light gray/lavender was hard to spot against the scene's blue-gray floor and
   teal reader nest. Cosmetic only, applies automatically to any future recording
   (scripted or teleop) since both load the same `scene.xml` -> `plate.xml`.
6. **Pre-grasp alignment** -- Ravi found the gripper kept bumping the plate's edge
   instead of straddling it cleanly. Root cause: the gripper's full opening (92mm)
   only clears the plate's short axis (85.48mm) by ~3mm per side, and teleop has no
   automatic yaw-alignment like the scripted expert does (`down_facing_quat` fed
   from a human-controlled `target_yaw`, not the plate's actual yaw). Added
   `hand->plate (xy)` distance and `hand yaw vs plate` to the status printout so
   there's something to align both against before descending.

**A5 is now FULLY closed -- tool built AND the real 50-episode deliverable done.**
Verified directly from the data (not assumed): `data/deck_to_reader_human/` has
exactly 50 episodes, 22,742 frames, correct schema (action/state/image shapes all
match the scripted dataset's). Spot-checked gripper behavior across three separate
sessions (the original archived 4, a random sample of the first 19, and the full
50) -- every transition is a clean, discrete 0.0/0.0920 jump, consistent with pure
manual `Space`-toggle control, no automatic/environmental release anywhere. Episode
lengths show a real learning curve: 497.9 frames avg for episodes 0-9, settling to
a stable ~430 avg by episodes 20-49, with the last 10 (433.1 avg) just as good as
the middle -- no end-of-session fatigue/degradation. Max length 584/600 steps,
comfortably clear of the cap throughout.

## Next step
**Draft and get Ravi's OK on an A6 spec** (none exists yet) -- the experiment
matrix: human-25/50, scripted-25/50/full(~300), mixed 25+25/50+50, trained on ACT
(all conditions) and Diffusion Policy (the 50-demo and mixed-50+50 conditions),
evaluated on the same 50 held-out `EVAL_SEEDS`, scripted expert as a baseline row.
Real open questions to settle as part of that spec, not just build around silently:
- **Scripted data at scale**: only 20 image-included scripted episodes exist (from
  A4's proof run). A6 needs 25/50/300 -- recording 300 locally at the measured
  ~96s/episode rate would take ~8 hours. Worth checking whether EC2-side rendering
  is actually faster before committing to that (A2's slowness finding was WSL2-
  passthrough-specific, never tested on a real Linux GPU box).
- **Human data is capped at 50** (today's real collection) -- fine for human-25/50,
  but means there's no human equivalent of scripted-full; matches `PLAN.md`'s
  experiment matrix design, which only asks for scripted-full, not human-full.
- **A4's 20-episode checkpoint was a proof run only** (3000 steps, not meant to
  perform well) -- A6's real conditions need full training runs, likely at
  `lerobot-train`'s own default schedule this time, not a truncated one.

## AWS Service Quota -- still pending, Ravi's action (flagged again 2026-12-21)
16 vCPUs requested for G/VT instances during A0, only 8 auto-approved. Not a
blocker through A5 (one instance at a time only ever needs 4 vCPUs) but matters
for **A6**, which wants up to 4 Spot instances in parallel -- capped at 2-way
instead of 4-way until this is resolved. Manual review for G/VT family increases
typically takes 1-3 business days, so this should go in before A6's window
(`PLAN.md` §5: Dec 21-27) gets much further along. Steps: Service Quotas console
(region switched to us-east-1) -> Amazon EC2 -> "Running On-Demand G and VT
instances" -> request increase to 16 -> repeat for "All G and VT Spot Instance
Requests" -> both likely need a short written justification given they exceed
auto-approval. Still not submitted as of this update.

Below this point are older "next step" entries, left for history:

**A3 is fully closed — A4 (training pipeline on EC2) is the next real deliverable.**
`record.py` works and only ever records successful episodes, so the expert's
zero-margin 95/100 doesn't block it — but the 2 known-open issues (push corner-
wedging, actuator-ringing grip loss) are still worth revisiting before recording the
large volumes A6 needs (scripted-full is ~300 episodes), since a lower real success
rate than 95/100-measured would mean more wasted attempts per successful episode,
not a correctness problem. A4 needs: an EC2 launch script in `cloud/` (g6.xlarge,
Spot, per `PLAN.md` §2), ACT training on ~100 scripted demos (recorded via
`bench_pilot/record.py --episodes 100`), checkpoint sync to S3, and `evaluate.py`
reporting success on the 50 held-out `EVAL_SEEDS`. Timeline is ~6 days behind the
original Dec 7-13 window for A3 (see `docs/PLAN.md` §5 and the timeline note above)
— A4 and A5 (teleop) both still need to happen before A6 can launch. AWS Service
Quota follow-up (16 vCPUs for A6 parallelism) is still not done; recommended before
A6's Dec 21-27 window given multi-day approval lead time.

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
