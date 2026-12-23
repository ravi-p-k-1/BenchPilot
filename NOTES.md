# NOTES — BenchPilot

Running log of decisions, bugs, and fixes. Feeds the README and interview talking points.

## A1 — Environment setup + rendering benchmark

**Env:** `uv` venv, Python 3.12.3. `lerobot[training]==0.6.1` (pulls torch 2.11.0,
torchvision 0.26.0), `mujoco` 4.1.0, `gymnasium`, `opencv-python-headless`, `pytest`.
Frozen to `requirements.lock`.

**Known issue — torch sees no CUDA locally.** `torch==2.11.0` resolved to a `cu130`
(CUDA 13.0) build, but the Windows NVIDIA driver (566.07) only supports up to CUDA
12.7, so `torch.cuda.is_available()` is `False` even though `nvidia-smi` sees the GPU
fine. Not a blocker: MuJoCo's EGL rendering talks to the driver directly, independent
of torch's CUDA build, and A4 training runs on EC2 (laptop GPU was only ever meant for
inference/rendering per `CLAUDE.md`). **Will need fixing before running a trained
policy locally** (e.g. eval demo videos) — fix is to reinstall torch pinned to a
cu121/cu124/cu126 wheel instead of the default cu130 one.

**Rendering benchmark** (`scripts/bench_render.py`, 300 frames, 240x320, minimal
box-on-plane scene; needed `sudo apt install libosmesa6-dev libglfw3` first — WSL2
ships EGL but not OSMesa/GLFW's system libs):

| backend | FPS  | result |
|---|---|---|
| egl    | 57.2 | ok |
| glfw   | 62.8 | ok |
| osmesa | 59.2 | ok |

**Decision (per A1's rule: >=60 FPS -> record on laptop):** `glfw` clears the bar at
62.8 FPS -> `RENDER_BACKEND = "glfw"` in `config.py`, dataset recording happens on the
laptop, `wrist` camera is a live option for A2 (not ruled out by a <60 FPS result).
`egl` is kept as `HEADLESS_RENDER_BACKEND` for pytest/CI, since `glfw` needs a display
(WSLg provides one interactively via `DISPLAY=:0`, but CI/headless runs shouldn't
depend on that) and EGL doesn't.

**Caveat to revisit in A2:** this benchmark used a single box, not the real scene
(robot arm + multiple stations + plate). Actual FPS with the full scene will be lower
— re-check once A2's scene is built in case the margin above 60 FPS wasn't enough.

## A2 — The lab scene

**Panda vendoring.** Sparse-cloned `franka_emika_panda` from
`google-deepmind/mujoco_menagerie` (not the whole multi-robot repo) into
`assets/panda/`. Only took `panda.xml` + its meshes + `LICENSE` — skipped the MJX
variants, standalone `hand.xml`/`panda_nohand.xml`, and the 2.2MB preview PNG, none of
which we use. ~33MB of meshes, acceptable to vendor per `PLAN.md` section 4 (not a
dataset/checkpoint, so not gitignored).

**Gripper widened**: finger joint range `0 0.04` -> `0 0.046` (80mm -> 92mm total
opening, clears the >=90mm target). Also updated actuator8's `gainprm` to
`0.046*100/255=0.01803921569` (was tuned for the old 0.04 range) and the `home`
keyframe's finger qpos, so the existing 0-255 ctrl scale still maps correctly across
the new full range.

**MuJoCo include quirk (cost ~20min to track down):** a `<compiler meshdir="...">`
declared *inside* a file that gets `<include>`d from elsewhere is silently ignored --
MuJoCo resolves that included file's mesh `file="..."` paths directly relative to the
included file's own directory, with no meshdir applied at all. Confirmed via a minimal
repro before touching the real files. Fix: flattened `assets/panda/assets/*.{stl,obj}`
up into `assets/panda/` directly (beside `panda.xml`) instead of fighting it, and
dropped the now-misleading `meshdir` attribute. Also hit a silent-wrong-camera bug from
forgetting `mujoco.mj_forward()` after `mj_resetDataKeyframe()` -- without it,
`cam_xpos`/`cam_xmat` (and all body world poses) stay at zero-initialized defaults, so
rendering silently uses a degenerate camera pose instead of erroring.

**Scene layout**: robot at the origin; four stations (deck, reader, incubator, hotel)
as static platforms with a 4-wall nest sized to the plate's footprint + 10mm clearance,
positioned in an arc within the Panda's ~0.855m reach. Incubator gets a translucent
visual-only shell (no collision) to read as an enclosure; hotel gets two blank shelves
stacked above its nest for the "rack" look. None of this is mechanized (doors,
occupancy) -- that's Part B.

**Validation** (`scripts/view_scene.py`): scene loads; plate dropped from z=0.15 settles
at z=0.0572 (matches the predicted deck-top 0.05 + plate-half-thickness 0.0072 almost
exactly) with 0.0 residual velocity -- no jitter, settles cleanly. `front` camera frames
the robot and all four stations correctly (verified visually).

**Rendering FPS re-check on the real scene -- big finding.** A1's single-box benchmark
hit 57-63 FPS on all three backends. On the real scene (robot + stations + plate): only
**~7.6 FPS** on both `egl` and `glfw` (nearly identical between backends -- a strong
signal the bottleneck isn't GPU compute). Confirmed via a quick experiment: hiding all
visual meshes and rendering collision-geoms-only still only reached **~19.4 FPS**, and
`nvidia-smi` showed just ~10% GPU utilization throughout. Root cause: WSL2's GPU
passthrough has real per-draw-call overhead, and the vendored Panda is ~67 separate
mesh pieces per frame vs A1's single box -- this is a draw-call-count problem, not a
raw rendering-power problem, so no quick fix (merging/simplifying meshes would help but
is real engineering effort, not attempted given the Dec 13-14 timeline).

Isolated physics from rendering to make sure the expert/eval loop itself isn't
affected: `mj_step` alone runs at **~78,000 FPS** -- stepping the simulation is not the
bottleneck at all, only image capture is.

**Decision (per A1's original rule, <30 FPS tier):** `RECORD_IMAGES_LOCALLY = False` in
`config.py`. A3's recorder records state+actions locally at full speed; rendering
dataset images becomes a separate replay pass (on EC2, or locally at ~7-19 FPS if that
proves acceptable for the dataset size we need) -- **added as an A3 task**, exactly as
A1's spec anticipated for this tier. Does not block A3's actual expert-development work
since the expert loop itself is physics-only, not render-bound.

**Grasp check** (`scripts/grasp_check.py`): placed the plate at the home-pose gripper's
grasp point (~0.1m along the hand's approach axis from the hand origin, oriented so
the plate's 85.48mm short axis -- not the 127.76mm long axis -- aligns with the
fingers' opening direction, since 92mm max opening can't span the long axis), then
closed the gripper. **First attempt failed**: a 1s closing ramp was slower than the
plate's free fall (nothing supports it mid-air without A3's descend-then-close IK, and
it reaches the floor in ~0.33s), so the fingers closed on empty air after the plate had
already dropped clear -- ended up flat on the floor, 0.52m below where it started.
Fixed by closing over 0.1s instead (real gripper closing speed is fast regardless; the
needed travel is tiny, ~3.3mm per finger from fully-open to touching the plate).
**Second attempt succeeded**: plate held at z~0.50 (vs. its ~0.52 start, so caught
after only ~2cm of fall), final velocity ~0.0007 m/s, 16 sustained contacts, and a
zoomed-in render confirms it visually -- held level between the fingertip pads, not
clipped through, not launched.

## A3 — Env, scripted expert, and recorder (IN PROGRESS, not cleared)

**Built:** `bench_pilot/ik.py` (damped least-squares, Jacobian-based), `bench_pilot/env.py`
(Gymnasium `reset`/`step`, 8-dim state obs, images off by default per
`RECORD_IMAGES_LOCALLY`), `bench_pilot/expert.py` (scripted pick-and-place),
`scripts/eval_expert.py` (gate-check script). Unit tests for `ik.py` (converges on
current pose and on a perturbed target) and `env.py` (obs shapes, seed
reproducibility, 600-step truncation) all pass.

**Current result: 52/100 (52%) on `EXPERT_TRAIN_SEEDS`.** CLAUDE.md requires >=95%
before this is used for data -- **NOT CLEARED. `record.py` has not been built yet**,
deliberately, since there's nothing valid to record until this bar is cleared.

**The debugging path here was long** (this consumed most of a session) and found
four real, non-obvious bugs, in order:

1. **A2's deck nest walls conflicted with A3's task.** The plate's randomized yaw
   (+/-15deg) means the gripper must rotate to match it, but the nest walls stay
   axis-aligned -- a rotated open-gripper footprint doesn't fit the same axis-aligned
   opening an unrotated approach would, clipping a wall corner and jamming the
   fingers (confirmed via `data.ncon`/contact geom names: the fingertip pads were
   contacting the wall AND the plate simultaneously). Fix: removed the deck's walls
   entirely -- `PLAN.md` section 3 only calls it a "pickup zone", not a nest; only the
   reader genuinely needs confinement, and the expert always re-orients to yaw=0
   before approaching the reader, so it never hits this at an angle.
2. **The stock Panda position actuators have a real steady-state gravity-sag error**
   (gainprm=kp, no gravity compensation -- intentional, that's Part C's job, not this
   scripted expert's) -- a joint-space residual of ~0.037 rad that plateaus rather
   than converging to zero, translating to several cm at the hand. Re-solving IK from
   the current state every step does NOT fix this on its own: `solve_ik` is a pure
   kinematic solve, so it converges to the identical joint target regardless of how
   well the actuator tracks it -- confirmed by tracing the Cartesian error through a
   descent phase and watching it plateau at a nonzero value instead of shrinking to
   zero. What actually cancels it is tracking the OBSERVED Cartesian error and
   nudging the commanded target further each step (integral-style correction),
   clamped (+/-8cm) so a large transient error during a big transit move can't wind
   it up into an unreachable target.
3. **Continuous per-step correction, while necessary for the approach, actively
   shook a marginal grip loose over hundreds of steps once the plate was grasped.**
   The grip reliably survived lift/reorient but consistently failed partway through
   the long lateral transit to the reader -- traced it to the integral correction's
   continuous small target nudges accumulating into enough jitter to walk the plate
   out from between the fingers, well after the grasp looked secure. Fix: switch to
   solving ONCE per phase and holding that joint target rock-steady once the plate
   is actually grasped, with a single delayed mid-phase correction (not continuous)
   to still cancel gravity sag.
4. **Large one-shot commanded jumps (the ~15cm descent to the plate, the ~0.5m
   lateral transit to the reader) let transient joint-space wobble disturb the grip
   or brush the plate before the gripper was even in position.** Fix: staged each
   into several smaller waypoints instead of one big jump.

**Grasp clearance recalibrated empirically.** `GRASP_CLEARANCE_M` (hand-origin-to-
grasp-point offset) moved from grasp_check.py's analytical estimate of 0.10 to 0.11,
found by sweeping 0.085-0.11 and checking contact geom names directly: 0.10
reliably caught the finger's main collision mesh (not just the small fingertip pads)
on the deck platform floor; 0.11 was the first value with zero platform contacts
while still touching the plate. The pad-offset geometry computed from hand.xml's
fingertip_pad_collision_* positions (~0.098-0.108m range) undershot what the actual
collision mesh needed by about a centimeter -- worth remembering if this gets
revisited, since the analytical number looked reasonable but wasn't quite right.

**Tried and reverted (both measured, both worse -- recorded so they don't get
re-attempted blind):**
- A velocity-based settling trigger for the single mid-phase correction (wait for
  the hand to actually stop moving, with a multi-step debounce against underdamped
  oscillation at gains 2000-4500, instead of a guessed fixed step) measured 41/100
  with more large outliers, vs the fixed-step version's 52/100. Reverted.
- Replacing the discrete transit waypoints with one continuously-interpolated
  reference trajectory (small per-step increments, in principle less prone to the
  big-jump wobble in point 4 above). This genuinely tracked MORE accurately in
  isolation (~5-7mm vs ~1.4-2.3cm) but scored WORSE overall (best case 0/100) --
  traced it to where the plate physically touches down mid-descent (a contact/slide
  event right as weight transfers from gripper to platform) being the dominant error
  source, not hand-tracking precision, and that didn't improve with a smoother
  approach path. Also hit and fixed two implementation bugs along the way worth
  remembering: (a) a diagonal straight-line interpolation (not lateral-then-descend)
  dips low while still far from the target xy and clips something near the robot's
  own base -- the two-segment "lateral at height, then descend at target xy" split
  from point 4 is load-bearing, not just a historical artifact; (b) a one-shot
  correction inside a per-step-recomputed trajectory must persist into the stored
  end-state, or the very next step silently recomputes the target fresh from the
  uncorrected endpoint and discards it.

**What's understood about the remaining gap:** of the ~48 failures at 52%, most
(~40) are "close misses" -- plate placement within 1.2-2.3cm of the 1cm tolerance,
with yaw/gripper/home-distance criteria already clean -- and a smaller number
(~8) are genuine drops/large misses (>3cm, up to ~19cm), likely specific
configurations (extreme yaw near the +/-15deg limit, or awkward IK solution
branches) that need their own investigation rather than a global parameter tweak.

**Next step:** this needs a fresh look, not more parameter sweeping on today's
approach -- candidates worth trying: addressing the touchdown contact/slide event
directly (e.g. a slower, more controlled final few mm of descent specifically
engineered around the contact event rather than just slower overall), investigating
the ~8 outlier seeds individually to see if they share a common cause, or
reconsidering whether the grasp itself needs to be more secure (less marginal width
margin) so transport and placement have more error budget to work with.

## A3 follow-up: online research + a gravity-compensation attempt (2026-12-14)

Searched for how others handle this before touching code further:
- Confirmed the diagnosis against MuJoCo's own source (a maintainer discussion on
  `qfrc_actuator` for position actuators): `force = kp*(ctrl - q)` with gear=1, a
  plain PD servo, zero gravity feedforward -- the steady-state sag is exactly what
  that equation predicts, not a bug in this file.
- MimicGen (NVIDIA's synthetic demo generation system) validated the overall
  approach direction here (object-centric replanning, interpolate-to-subtask-start,
  re-observe before the next subtask) but notably also checks subtask success
  before proceeding, which this file doesn't do -- worth adding.
- Found a specific, different mechanism worth trying later: "Reactive Correction of
  Object Placement Errors" (arXiv 2302.07795) -- detect a misplaced object after
  initial placement and correct it with a secondary push, rather than trying to
  make one placement attempt perfect. Not attempted today (would need conditional
  phase logic -- skip entirely when already within tolerance -- that the current
  linear PHASES list doesn't support without a bigger refactor); flagged as the
  most promising untried lead.
- Multiple sources confirmed "slow down specifically as the surface enters final
  range" is standard practice for exactly this kind of placement precision problem.
  Tried a properly-isolated version (added a `descend_reader_10` sub-phase so only
  the last ~1.5cm of descent got extra dedicated time, instead of slowing the whole
  second half as tried previously) -- measured WORSE (11/100) than the 52/100
  baseline, apparently from interacting badly with the existing fixed-step
  mid-phase correction (more sub-phases means more correction trigger points at
  different relative timings). Reverted.

**Tried implementing actual gravity compensation** (the "textbook" fix the MuJoCo
discussion confirms, normally Part C's territory per `CLAUDE.md`, but Ravi gave an
explicit one-off OK given the time pressure): feedforward `ctrl = target +
qfrc_bias/kp` using MuJoCo's own gravity+Coriolis estimate, added inside
`env.py`'s `step()` (action's meaning -- an absolute joint position target --
stays the same; this only changes how faithfully the actuator tracks it, same as
a real robot's firmware-level gravity comp). **In isolation this worked exactly as
expected**: a held joint target's tracking error, which previously plateaued at
~0.037 rad, now converges to ~0.000000. **But the full expert pipeline got WORSE
overall (3-11/100 across a few re-tuning attempts, vs the existing 52/100)** --
re-swept `GRASP_CLEARANCE_M` (which had been empirically tuned to 0.11 specifically
to account for the old sag) down to 0.10/0.105, and separately tried disabling the
now-likely-redundant mid-phase correction, neither recovered the old success rate.
**Reverted entirely** -- `env.py` and `expert.py` are back to the exact 52/100
configuration. Root cause of the regression isn't nailed down: likely the sag
being gone changes transient (not just steady-state) dynamics during the
descent/touchdown events in ways that interact with the already-fragile
grasp/contact physics, not just a simple "now overcorrecting" problem (disabling
the correction didn't fix it either). **Gravity compensation is probably still the
architecturally correct direction long-term** (it's what a real robot's firmware
does, and it did measurably fix the thing it was meant to fix) **but needs the
whole pipeline (grasp clearance, waypoint timing, possibly the correction logic
entirely) re-tuned around it as a unit, not a drop-in swap into the existing
52%-tuned pipeline** -- worth a dedicated session, not a quick addition to this one.

## A3: reactive push-correction implemented -- 52% -> 80% (2026-12-14)

Implemented the push-correction lead from the research above (Ravi gave explicit
blanket permission to go past the normal Part C boundary for the rest of this work,
given the time pressure -- noted here, not silently assumed). **Result: 80/100**, up
from 52/100. Three real bugs found and fixed along the way, each one genuinely
non-obvious:

1. **Wrong height reference (same mistake as the very first grasp height bug in
   A2's NOTES).** `GRASP_CLEARANCE_M` is an offset ABOVE the platform, not an
   absolute world z -- used it as an absolute z for the push height, putting the
   hand ~5cm too low (near/below the platform), so the arm never even reached the
   plate. Fixed by adding `self._reader_pos[2] +` like `at_reader_height()` already
   does. Worth remembering: this exact class of bug (forgetting the base-height
   term) has now happened twice.
2. **Driving the gripper fully closed (width target 0) with nothing between the
   fingers makes the finger MESHES collide with EACH OTHER** (confirmed via
   `ncon`: ~80 contact pairs between left_finger and right_finger geoms), since the
   stock model has no real mechanical stop preventing that -- normal grasping never
   hit this because the object always stopped full closure first. The fingers got
   permanently stuck a hair past their joint limit and never responded to an "open"
   command again for the rest of the episode. Tried avoiding it with a small
   positive width target instead of 0 (0.0: 81/100; 0.02: 79; 0.04/0.06: 77; 0.08:
   76 -- monotonically worse, tighter contact pushes more reliably) before finding
   the actual fix: added `<exclude body1="left_finger" body2="right_finger"/>` to
   `panda.xml`'s `<contact>` block, the same pattern the model already uses for
   hand<->finger pairs. Confirmed `scripts/grasp_check.py` still passes -- this
   only affects finger-on-finger contact, not finger-on-object grasping.
3. **The push's clearance distance (how far behind the plate the pusher starts) is
   based on the plate's worst-case diagonal (~7.7cm)**, which occasionally placed
   the start point into the reader nest's CORNER (where two walls meet -- the
   reader keeps its nest, unlike the deck, which had its walls removed in an
   earlier A3 bugfix). Confirmed via `ncon`: the pusher got wedged against both
   `reader_wall_back` and `reader_wall_right` simultaneously. Tried computing the
   clearance per-direction against the plate's actual (known-aligned-by-now)
   rectangle instead of the diagonal -- measured WORSE overall (76/100) and didn't
   even fix the targeted case, so reverted; swept the contact gap distance instead
   (0.01/0.015: 80; 0.02: 79; 0.025: 78) -- no improvement there either. **Not
   fixed** -- flagged as a follow-up requiring genuine corner-aware path planning
   (e.g. detecting a push direction that points near a corner and routing an
   L-shaped path around it instead of a straight line), not a parameter tweak.

**Design, for reference:** after `retract` (hand lifted clear -- doing this check
before the hand clears the area was an actual bug tried first: a 0/100 regression,
since even a "no-op" push then left a closing gripper sitting right on the
just-released plate), read the plate's real resting position. If the miss is below
~0.7cm (not worth risking disturbing an already-good placement) or above 4cm
(likely a different failure mode -- a drop/bad grasp -- that a rigid push isn't the
right tool for), do nothing (a true no-op: hold the current hand position through
all four push phases). Otherwise: position a near-closed gripper behind the plate
(opposite the error direction, cleared by the plate's diagonal + gap), descend to
table height, slide across by the error distance plus a small overshoot, lift away,
then proceed to `return_home` as before.

**Current failure breakdown (20/100):** 13 near-misses (1.2-2.3cm -- mostly the
corner-wedging case above, where the push partially engages but the hand stalls
partway, sometimes ~11cm short of its own kinematic target despite that target
solving fine via `solve_ik` in isolation -- root cause of the stall itself still
not nailed down, separate from the corner-wedging diagnosis) and 7 large misses
(7.6-19cm, confirmed PRE-EXISTING: error was already above the 4cm skip threshold
before the push phase even began, so these are untouched by push -- genuine
drop/bad-grasp failures from earlier in the episode, a different problem needing
its own investigation).

## A3: investigated the 7 large-miss (drop) failures (2026-12-14, same session)

Traced all 7 of the "large miss, confirmed pre-existing" failures from above and
found something cleanly reproducible: **all 7 lose the grip at the exact same
phase AND the exact same step count** (`descend_reader_30`, step 345 overall,
identical regardless of seed). Not a coincidence -- the fixed phase-budget
schedule means every episode hits this phase at an identical step count, so a
systematic (not random) cause was likely.

**First hypothesis (wrong, but worth recording why):** suspected the single
mid-phase correction in `_held_target` (fires at a fixed `phase_step==18`
regardless of how far the phase has actually converged) -- `descend_reader_30`
still had ~4cm left to travel at that point (a bigger remaining descent than most
phases have left by step 18), so correcting from a still-converging state seemed
like a plausible jolt. Added a guard (`_held_target` now skips the correction
unless the residual error is already under 2.5cm) as a real improvement
regardless (more robust in principle -- never corrects mid-transit) and reran the
exact same trace: **identical behavior, bit-for-bit, down to 5 decimal places**.
The correction was never the cause. Kept the guard anyway (strictly safer, costs
nothing) but this ruled out the hypothesis cleanly rather than leaving it
ambiguous.

**Actual mechanism (established by close tracing, not fully fixed):** hand
position shows ordinary underdamped ringing (a few mm reversal) as the arm
settles into `descend_reader_30`'s held target after a long continuous descent
since `lift` -- a normal PD-actuator dynamic, nothing wrong with it in isolation.
For most seeds this ringing is well within the grip's margin. For these specific
7, the grip is apparently already more marginal (likely from slightly
off-center contact at the original `close_gripper` -- not confirmed), and the
ringing is just enough to dislodge it: gripper width holds rock-steady at ~0.085
through the ringing, then starts collapsing toward 0 a few steps later (the
fingers close further once nothing blocks them, confirming the plate had already
slipped free).

**Tried giving `descend_reader_60` (the phase before) more settle time** (30->50
steps) so less momentum carries into `descend_reader_30`: fixed 3 of the 7
(18, 54, 70 -- dist dropped from 7-11cm down to 1.7-2.4cm, in range for a future
push-correction pass) but the full 100-seed run REGRESSED badly (47/100) --
the added budget pushed several episodes' total step count close enough to
`MAX_EPISODE_STEPS` (600) that other placements that used to have enough
remaining budget no longer did. Reverted.

**Not fixed. For a future session:** the real fix likely needs freeing budget
from elsewhere in the sequence (not just adding more) so `descend_reader_60` can
settle longer without pushing the total over budget, or addressing why these
7 seeds' grasps are more marginal in the first place (the deeper, more
robust fix, but a bigger investigation -- would mean tracing contact quality at
`close_gripper` across many seeds, not just these 7).

## A3: expert CLEARS THE 95% GATE -- 80% -> 95% (2026-12-14, same session)

Picked the large-miss investigation back up and found the earlier "more settle
time regressed everything" result (above) was itself built on a bug: a sweep
script indexed `PHASES[9]` thinking it was `descend_reader_60`, but that's
`above_reader` -- off by one. The REAL `descend_reader_60` is index 10. Redone
with the correct index, the result reversed completely: **shorter dwell time at
this phase makes things BETTER, not worse** (30 steps: 80/100; 12 steps: 93/100;
50 steps: 47/100 -- smoothly monotonic once indexed correctly). Mechanism: this
phase is a pure pass-through waypoint (nothing about the task cares where the arm
is mid-transit), so there's no benefit to dwelling there, and apparently real
cost -- the longer the hold, the more exposure to whatever marginal
grasps have to the ordinary PD-actuator ringing discussed above. Confirmed this
is specific to waypoint-only phases, not universal: `descend_to_reader` (the
FINAL placement phase, where the single mid-phase correction actually needs to
converge) showed the opposite pattern -- shortening it from 70 regressed hard
(down to 26/100 at 30 steps), confirming it genuinely needs its long dwell for
placement precision. Tested the other waypoint-only phases individually
(`lift`, `reorient`, `transit_33`, `transit_66`, `above_reader` all shortened to
12) -- each one INDIVIDUALLY regressed slightly (87-93/100, vs 94/100 baseline)
when tested alone, so this "shorter is better" property does NOT generalize to
every held phase -- it's specific to `descend_reader_60`/`descend_reader_30`.
Also worth noting as a tooling lesson: this whole investigation branch was
nearly derailed by a silent indexing bug in a throwaway sweep script, not the
actual simulation -- worth double-checking `PHASES[i][0]` matches the intended
name before trusting a sweep result, especially after the list has been edited.

Also found **`push_move`'s budget had been left at 40 from an earlier experiment
that measured identically whether it was 15 or 40** -- reclaimed the 25 unused
steps back to 15, which is what revealed there was real slack (585->560 total)
to work with for the fix above in the first place.

Ran a joint grid search over `descend_reader_60`/`descend_reader_30`'s budgets
(8-14 each) rather than tuning them independently, since they're adjacent and
could interact: **`(8, 8)` -> 95/100**, clearing the >=95% gate for the first
time. Reproducible (reran `eval_expert.py` twice, identical 95/100 both times --
the simulation is fully deterministic given fixed seeds). Note this is
**exactly** at the threshold with zero margin, not a comfortable pass -- worth
being honest about rather than treating it as a solid green light; a future
session could still look for a configuration with real margin above 95% (e.g.
continuing to investigate the 2 still-known issues: the corner-wedging push
case and the grip-ringing-on-marginal-grasps case, which together account for
the remaining ~5 failures) before fully trusting this for large-scale data
generation.

**bench_pilot/expert.py's final PHASES configuration**, for reference:
`above_plate`(40) -> `descend_60`(30) -> `descend_30`(30) -> `descend_to_plate`(30)
-> `close_gripper`(15) -> `lift`(40) -> `reorient`(40) -> `transit_33`(30) ->
`transit_66`(30) -> `above_reader`(30) -> `descend_reader_60`(8) ->
`descend_reader_30`(8) -> `descend_to_reader`(70) -> `open_gripper`(15) ->
`retract`(20) -> `push_approach`(15) -> `push_descend`(15) -> `push_move`(15) ->
`push_retract`(15) -> `return_home`(20). Total 516 of 600 max steps.

## A3 — record.py (LeRobotDataset v3.0 writer), 2026-12-19

Fixed a stale docstring first: `expert.py`'s module docstring still said "52/100,
NOT YET CLEARED" from before the 80% -> 95% tuning session — updated to the real
95/100 result and its margin caveat.

**`bench_pilot/record.py` built and working.** LeRobot 0.6.1's actual dataset-writer
API (not documented anywhere obvious — found by introspecting
`lerobot.datasets.lerobot_dataset.LeRobotDataset` and
`lerobot.datasets.dataset_writer.DatasetWriter` directly):
- `LeRobotDataset.create(repo_id, fps, features, root, ...)` returns a write-mode
  dataset. `features` is a dict like
  `{"action": {"dtype": "float32", "shape": (8,), "names": [...]}, "observation.state": {...}}`
  — `timestamp`/`frame_index`/`episode_index`/`index`/`task_index` are NOT declared
  here, they're auto-managed.
- `dataset.add_frame(frame)` takes a dict of `{feature_name: value, "task": "<str>"}`
  for ONE timestep — caller must NOT pass `timestamp`/`frame_index`, those are
  computed from the running frame count and `fps`.
- `dataset.save_episode()` commits the buffered frames and auto-increments
  `episode_index` (from `meta.total_episodes`). `dataset.clear_episode_buffer()`
  discards the buffered frames instead, WITHOUT consuming an episode-index slot —
  this is what lets a failed episode just be dropped cleanly.
- `dataset.finalize()` must be called once at the end, or footer metadata never gets
  written and the dataset won't reload. Idempotent.

**Design decisions:**
- **Only successful episodes are recorded.** A failed episode would be bad
  demonstration data (teaches the wrong behavior), so `record_dataset()` keeps
  trying incrementing seeds until it collects the requested number of SUCCESSES,
  silently skipping failures via `clear_episode_buffer()` — not a fixed attempt
  count. At 95% expert success this costs ~1 extra attempt per ~20 episodes, not
  worth tracking separately.
- **Frame pairing**: `observation.state` for frame *t* is the state the action was
  computed FROM (before `env.step`), not the result of it — the standard
  imitation-learning convention (state_t, action_t) -> state_{t+1}. Easy to get
  backwards by grabbing `obs` after `step()` instead of before.
- **Seeds start at 100** (`RECORD_SEED_START`), not 0 — deliberately distinct from
  both `EXPERT_TRAIN_SEEDS` (0-99, used to tune/gate the expert itself) and the
  held-out `EVAL_SEEDS` (10000-10049) — recorded training data shouldn't reuse
  either range.
- No images recorded (`use_videos=False`, and no image features declared at all) —
  matches `RECORD_IMAGES_LOCALLY=False` from A2's rendering-FPS finding. Deliverable
  6 from `docs/specs/A3.md` (a replay/render pass) is still outstanding — explicitly
  the lowest-priority A3 item per the spec, deferred.

**Verified**: `tests/test_record.py` (new) records 2 episodes into a tmp dir and
reloads via `LeRobotDataset(...)`, checking episode/frame counts and per-frame
shapes — passes, and all 14 project tests still pass. Also ran the real CLI
(`python -m bench_pilot.record --episodes 20`) end to end: 20 successful episodes,
10,100 total frames, reloads correctly with `fps=30` and the expected
`action`/`observation.state` feature keys, each shape (8,). Took ~17s wall-clock
for 20 episodes (physics + IK, no rendering) — recording a few hundred episodes for
A6 later will still be fast locally.

## A4 — spec drafted, IAM blocker confirmed + least-privilege policy drafted (2026-12-19)

Drafted `docs/specs/A4.md`. One real finding that shaped it: `lerobot` 0.6.1 ships its
own training CLI (`lerobot-train`, console script -> `lerobot.scripts.lerobot_train`),
so A4 doesn't need a custom training loop, just a correct config pointing it at our
dataset + ACT. Evaluation still needs `bench_pilot/evaluate.py` to be custom, since
success is task-specific (plate position/yaw tolerance) and `lerobot-eval` has no way
to know that.

**Confirmed the IAM blocker is still real**, by directly testing the CLI (not just
reading old notes): `aws ec2 describe-instances` -> `UnauthorizedOperation`, `aws s3
ls` -> `AccessDenied`, both on the laptop CLI identity. This was flagged "must resolve before
A4" on 2026-12-12 and never actioned.

**Drafted a least-privilege IAM fix** (`cloud/iam/`, not yet applied — waiting on
Ravi): rather than just granting broad `ec2:*`/`s3:*` (the obvious quick fix), scoped
it down:
- the laptop CLI identity gets `RunInstances` restricted by Condition to `g6.xlarge` +
  `us-east-1` + requiring the launch to tag `Project=BenchPilot` (so a leaked key
  can't launch something bigger/pricier); `TerminateInstances` restricted to
  instances already tagged `Project=BenchPilot` (can't touch the AgentGuard project's
  resources on this shared account); `CreateTags` restricted to the moment of
  `RunInstances` only (`ec2:CreateAction` condition); S3 access scoped to one named
  bucket's ARN, not `arn:aws:s3:::*`.
- The EC2 instance itself gets its OWN separate role (`benchpilot-training-instance-
  role`, S3-only on the same bucket) rather than being handed the laptop CLI identity's own
  keys via user-data -- avoids copying a long-lived key (shared with the AgentGuard
  project) onto a disposable public-cloud box. the laptop CLI identity gets `iam:PassRole`
  scoped to exactly that one role ARN, conditioned on `iam:PassedToService =
  ec2.amazonaws.com` -- deliberately avoiding the classic `PassRole` + `RunInstances`
  privilege-escalation path (a broad `Resource: "*"` PassRole would let this identity
  launch an instance with ANY role attached, including an admin one).
- All three JSON files validated as parseable; not yet attached to anything in AWS
  (needs Ravi's console access -- Claude Code's own credentials don't have IAM write,
  by design, so this can't be self-applied even if it wanted to). Step-by-step
  instructions in `cloud/iam/README.md`.

## A4 — cloud/ scripts written, IAM applied and verified, NOT launched yet (2026-12-19)

Ravi applied `cloud/iam/README.md`'s steps (one fix along the way: the policy used
`ec2:RequestTag/Project`, which doesn't exist -- AWS's console validator caught it.
The correct key for a tag applied AT CREATION TIME is the global `aws:RequestTag/
<key>`, not a service-specific one; `ec2:ResourceTag/<key>` IS valid and is for
checking tags on an EXISTING resource, which is why `TerminateInstances`'s condition
was already correct and didn't need changing). Verified clean: `aws sts
get-caller-identity`, `aws ec2 describe-instances` (empty list, not
`UnauthorizedOperation`), `aws s3 ls` on the bucket (empty, not `AccessDenied`).

Wrote the three scripts from `docs/specs/A4.md`'s deliverable list:
- `cloud/bootstrap.sh` -- EC2 user-data, runs automatically as root on first boot:
  clones the repo, installs `uv` + a Python 3.12 venv from `requirements.lock`,
  asserts `torch.cuda.is_available()` (fails loudly, non-zero exit, if the GPU isn't
  visible). Logs to `/var/log/benchpilot-bootstrap.log` so progress is readable via
  SSH or the EC2 console's "Get system log" even without a key pair.
- `cloud/launch_training_instance.sh` -- launches one Spot `g6.xlarge`, AMI
  `ami-0ac9f3bdd8b661bad` (Deep Learning OSS Nvidia Driver AMI, GPU, PyTorch 2.11,
  **Ubuntu 24.04** -- picked to match our own dev environment; looked up via a
  read-only `aws ec2 describe-images` call, not hardcoded from memory). Tags the
  instance `Project=BenchPilot` (required -- the IAM policy denies `RunInstances`
  without it), attaches `benchpilot-training-instance-role` via instance profile,
  passes `bootstrap.sh` as user-data, saves the instance ID to `cloud/.last_instance`
  (gitignored -- runtime state, not config) for the teardown script to pick up.
  Assumes a default VPC exists in us-east-1 (true unless deliberately removed) and
  doesn't touch security groups -- SSH access, if wanted, is a one-time manual
  console step (add an inbound rule), not handled here, since that would've needed
  IAM permissions beyond what was granted.
- `cloud/terminate_training_instance.sh` -- reads `cloud/.last_instance`, terminates,
  and waits (`aws ec2 wait instance-terminated`) for AWS to actually confirm the
  state, not just that the API call was accepted.

All three are `chmod +x` and pass `bash -n` (syntax-only check). **Deliberately not
executed** -- Ravi asked to hold off launching anything real until he says so, and
separately asked to always be told explicitly before any AWS resource gets
created/deleted going forward (noted in memory, not just this session).

## A4 — real launch/terminate test, two more IAM bugs found and fixed (2026-12-19)

Ravi asked to actually test launch + terminate for real (pre-approved skipping a
second confirmation before the terminate step specifically). Found and fixed two
more real IAM issues along the way -- both are genuinely subtle AWS behaviors, not
typos like the `RequestTag` one earlier:

1. **`ec2:RunInstances` on `Resource: "*"` still got denied** with
   `UnauthorizedOperation ... on resource: arn:aws:ec2:...:network-interface/*`.
   Root cause: `RunInstances` is authorized separately against EVERY resource type
   the launch touches (instance, network-interface, subnet, volume, image,
   key-pair) -- not just the instance being created. The `ec2:InstanceType`
   condition key only exists in the request context when AWS evaluates the
   **instance** resource; it's simply absent when evaluating e.g. the
   network-interface. A `StringEquals` condition on a key that's missing from the
   context evaluates to **false**, not "skipped" -- so that condition silently
   denied the network-interface check even though `Resource: "*"` should have
   matched syntactically. Fix: split into two statements -- one scoped to
   `arn:...:instance/*` carrying the real restrictions (instance type + required
   tag), and one covering the other resource types (network-interface, subnet,
   image, volume, key-pair, security-group) with only the region condition, since
   `ec2:InstanceType` doesn't apply to them at all.
2. **`AuthFailure.ServiceLinkedRoleCreationNotPermitted`** -- the account had never
   launched a Spot instance before, so AWS tried to auto-create the
   `AWSServiceRoleForEC2Spot` service-linked role as part of the call, which
   `agentguard-dev` can't do (no `iam:CreateServiceLinkedRole`, deliberately). This
   is a one-time, account-level thing, not a recurring permission gap -- rather
   than grant that permission permanently for a one-time bootstrap event, Ravi ran
   `aws iam create-service-linked-role --aws-service-name spot.amazonaws.com`
   himself via CloudShell (an identity with IAM write, not `agentguard-dev`). Works
   for every future Spot launch on this account from now on.

Also added `ec2:DescribeVolumes`, `ec2:DescribeSpotInstanceRequests`,
`ec2:GetConsoleOutput` to the read-only statement -- all genuinely read-only, needed
so residual-resource checks and bootstrap-progress checks don't themselves require
going back to the console for yet another permission.

**Third attempt launched successfully**: `i-027891e7dbe2740f2`, `g6.xlarge` Spot,
us-east-1d, reached `running`, public IP assigned. Polled `get-console-output` for
~5 minutes (via a backgrounded poll loop, not a blind wait) looking for
`bootstrap.sh`'s own `"[bootstrap] done"` marker or an error signature -- got
**no console output at all** in that window. Rather than let a billable GPU instance
idle further just to watch a log, terminated it once the actual goal of this test
(prove the IAM policy + launch/terminate scripts work end-to-end) was already
confirmed. **Open item**: `bootstrap.sh`'s internal success (clone, venv, CUDA
check) was NOT verified this round -- next real test should either poll longer or
launch with an SSH key (`cloud/launch_training_instance.sh <key-name>`) for direct
log access instead of relying on console output, which can be slow to populate.

**Residual-resource sweep after terminating** (Ravi asked to always check this):
confirmed `terminated` state via the teardown script's own wait, then independently
re-checked -- zero EBS volumes anywhere in the region (root volume's
`DeleteOnTermination` default held), network interface + security group were both
set to auto-delete in the launch spec (confirmed via the Spot request's
`LaunchSpecification`), and no new security group was created (used the VPC's
existing default). One finding that looked like a residual but isn't: the Spot
instance request (`sir-bwmg2a3g`) still shows `State: active, Status: fulfilled`
after the instance is terminated -- this is normal, documented behavior for
`Type: "one-time"` requests (the request record reflects "successfully fulfilled
once," not the current instance state) and does NOT mean anything could relaunch --
`InstanceInterruptionBehavior: "terminate"` + `Type: "one-time"` both confirm no
retry/persistence logic is attached. Not billable, nothing to clean up.

**Total cost**: one `g6.xlarge` Spot instance (~$0.80/hr list rate) for ~12-14
minutes end to end -- a few cents.

## A4 — bootstrap.sh verified via SSH; open item closed (2026-12-20)

Closed the one open item from the test above: whether `bootstrap.sh` actually works
inside the instance, not just whether the instance launches/terminates cleanly.

Needed an EC2 key pair for direct SSH access (console output alone never populated
in the earlier test). Two real snags creating one, both one-time/setup issues, not
IAM-policy bugs:
- **Key pairs are region-scoped**, unlike IAM users/roles. First key was created in
  the wrong region (not `us-east-1`) and `RunInstances` correctly rejected it
  (`InvalidKeyPair.NotFound`) -- recreated it with the console's region selector
  explicitly set to `us-east-1` first.
- **The default VPC's default security group does not allow external SSH** --
  it only allows traffic between instances already in the same security group
  (a self-referencing rule, no `0.0.0.0/0`/specific-IP ingress). Not something
  `agentguard-dev` can fix itself (no `ec2:AuthorizeSecurityGroupIngress` granted,
  deliberately) -- Ravi added an inbound rule (SSH, port 22, source "My IP") via the
  console, a one-time fix that also covers future launches using this same default
  security group.

With SSH working, launched again (`i-0f58a43abd473f6b9`) and ran
`ssh ubuntu@<ip> 'tail -n 60 /var/log/benchpilot-bootstrap.log'` directly -- full
confirmation: the repo cloned, `uv pip install -r requirements.lock` completed with
`torch==2.11.0`/`torchvision==0.26.0` (matching the pinned versions exactly, not
whatever the DLAMI's bundled conda env happened to have), and the CUDA check passed:
`CUDA OK: NVIDIA L4`. `"[bootstrap] done"` marker present. Terminated immediately
after confirming -- independently re-verified `terminated` state and zero residual
EBS volumes, same as the prior test.

**A4's infrastructure is now fully proven**: IAM permissions correct, launch/
bootstrap/terminate all verified working end-to-end against the real account, GPU
confirmed visible to torch. Nothing left to de-risk on the plumbing side before the
real training run.

## A4 — first real training run succeeds end-to-end (2026-12-20/21)

**Found a real, architectural training blocker, not a config typo.** First attempt
to train ACT on the state+action-only dataset failed validation:
`ValueError: You must provide at least one image or the environment state among
the inputs.` ACT's `validate_features()` rejects a policy fed only
`observation.state`. This isn't just an API quirk to work around -- the task
randomizes the plate's position every episode, so a policy that only sees its own
joint angles has no way to perceive the one thing that varies between episodes.
This is exactly why `PLAN.md`'s locked observation spec always included a `front`
camera as required; A3 had deferred the "replay/render pass" (deliverable 6) that
would add it, and it turned out not to be optional polish.

**Extended `bench_pilot/record.py` with `--with-images`** rather than writing a
separate replay script, since the sim is fully deterministic given a seed --
re-running the scripted expert with rendering on IS the replay. Full
rationale/design in the `record.py` commit and NOTES entry above (timing findings:
raw image storage vs video encoding made no measurable difference -- ~96s/episode
either way, confirming MuJoCo rendering itself is the bottleneck, matching A2's
original ~7.6-19 FPS finding; my first theory that video encoding was the
bottleneck was wrong). Recorded 20 episodes with images (~31 min locally) rather
than the full 100, specifically to de-risk the training pipeline cheaply before
committing more time -- full 100-episode (or A6's ~300-episode `scripted-full`)
image recording is a separate, bigger problem flagged for later (~2.5-8 hours
locally at this rate; worth checking if EC2 rendering is faster, since A2's
slowness finding was WSL2-passthrough-specific, not necessarily true on a real
Linux GPU box).

**Second training blocker, also real**: `lerobot-train` defaults to
`policy.push_to_hub=true`, which then requires a `repo_id`. Fixed with
`--policy.push_to_hub=false` -- also a good catch independent of the crash, since
we explicitly must not publish to HF until the contract check clears.

**Third issue: the 100k-step default would have taken ~18+ hours** at the observed
~1-2 steps/sec on this tiny 20-episode dataset. Caught after confirming the job was
actually running (real GPU steps, ACT + ResNet18 vision backbone loading
correctly) -- stopped it (hit a `pkill -f` self-matching gotcha killing the SSH
session instead of the target process; fixed with the standard `[l]erobot-train`
bracket trick) and relaunched with explicit `--steps=3000 --save_freq=1000`.

**Result: training completed successfully.** All 3000 steps, checkpoints saved at
1000/2000/3000, final loss 0.806 at step 3000. A `terminate called without an
active exception` appeared in the log AFTER "End of training" was already logged --
a benign CUDA/DataLoader-worker shutdown-time crash, not a training failure; the
checkpoint was already written to disk by that point. Synced the final checkpoint
to S3 (590.9 MiB) and downloaded it locally to `checkpoints/act_scripted_20/003000/`
(gitignored). Instance terminated, independently reverified zero residual volumes.

**A4's pipeline is now proven completely end-to-end**: IAM, launch, bootstrap,
image-inclusive recording, real ACT training with a real checkpoint, and clean
teardown have all actually happened against the real account. Only
`bench_pilot/evaluate.py` (load the checkpoint, run the 50 held-out `EVAL_SEEDS`,
report success rate + save videos) remains before A4 is fully closed. No real
quality expectations for THIS checkpoint -- 20 episodes / 3000 steps is a proof run,
not a converged policy.

## A4 — evaluate.py built and smoke-tested; A4 fully closed (2026-12-20)

Built `bench_pilot/evaluate.py`. One real fix needed beyond the obvious: the
checkpoint's saved pre/post-processor pipelines have the TRAINING machine's device
(`cuda`) baked into their `device_processor` step, so loading them on this
CPU-only laptop needs an explicit `preprocessor_overrides`/`postprocessor_overrides`
device override passed to `make_pre_post_processors` -- `policy.to("cpu")` alone
isn't enough, since that only moves the policy's own weights, not the separately-
saved/loaded processor pipeline.

Per Ravi's tightened standing instruction (ask before long-running tasks, not just
announce), flagged the full 50-seed eval's real cost (~95 min, rendering-bound,
same bottleneck as recording) before running it. Ravi's own question --
"didn't we think to record 100 episodes first?" -- correctly identified that running
the FULL 50-seed eval against a checkpoint we already know isn't meant to perform
well wouldn't teach us anything; what actually needed proving was just that the
eval loop itself works. Added `--num-seeds` to `evaluate.py` for exactly this kind
of smoke check, ran 5 seeds (~1 min, not 95): **0/5 success (expected, not a bug)**,
2 eval videos saved correctly (~1.1-1.2MB mp4s, 240x320). One sent to Ravi directly.

**A4 is now fully closed** -- every deliverable in `docs/specs/A4.md` has actually
run against the real account: IAM, launch/bootstrap/terminate, image-inclusive
recording, real training, real evaluation with video output. The real decision
left is a NEW one, not part of closing A4: whether to record the full dataset
(100+ episodes) and retrain for a checkpoint actually worth evaluating at full
scale -- that's a deliberate follow-up, not something to fold into "prove the
pipeline once."

## Known rough edges

**Known rough edge, not blocking (A2):** the `wrist` camera (mounted in `panda.xml`'s `hand`
body) renders but clips through the hand's own geometry at its current offset
(`pos="0 0 0.05"`), showing a dark semi-transparent silhouette in part of the frame.
Cosmetic for now since `front` is the required camera and `wrist` is optional; revisit
the offset if `wrist` actually gets used.

## A5 — teleop built, iterated through real usability problems (2026-12-21)

Drafted `docs/specs/A5.md`, built `bench_pilot/teleop/keyboard_teleop.py`. Moved
`down_facing_quat` from `expert.py` into `ik.py` (shared convention, now used by
both scripted and human control) -- verified the move is behavior-preserving
(`eval_expert.py` still reports exactly 95/100 after it).

Pre-checked the one real unknown with `scripts/teleop_window_check.py` before
building the real thing: everything rendered so far this project used MuJoCo's
OFFSCREEN renderer (saves to PNG/video, no real window) -- confirmed WSLg actually
displays an interactive on-screen window with working keyboard focus on this
machine, which was untested until now.

Four real problems found only once Ravi actually drove it, not from code review:

1. **`FileExistsError` on a second session.** `LeRobotDataset.create()` refuses a
   path that already exists (safety guard). Teleop is meant to run across many
   sessions (unlike `record.py`'s typical one-shot full regeneration) -- fixed by
   using `LeRobotDataset.resume()` when the root already exists, `create()` only
   for a genuinely fresh path. Seed counter on resume starts from
   `TELEOP_SEED_START + dataset.num_episodes` so repeated sessions don't reuse seeds.
2. **Consistent timeouts + "I forget the home position."** There was zero feedback
   of any kind -- no indication of distance to home, distance to target, or
   remaining step budget. Added a periodic terminal status printout (every 15
   steps). Also raised `TELEOP_TRANSLATION_STEP_M` (0.004->0.008) and
   `TELEOP_YAW_STEP_RAD` (0.03->0.05): the math on the old rate was tight even in
   theory against the fixed 600-step budget (~0.6m lateral + up to ~0.6m vertical
   round trip), before counting correction/learning-curve steps. Deliberately did
   NOT raise `MAX_EPISODE_STEPS` itself -- it's the task's own locked definition,
   shared with the scripted expert; changing it for human episodes only would make
   human vs. scripted data not comparable for A6.
3. **The status printout itself caused a real false read.** Ravi saw
   `plate->reader: 0.01m` against a `< 0.01m` threshold and asked if that counted --
   genuinely unanswerable from 2 rounded decimals (could be 0.0094, could be
   0.0103). Rewrote `_print_status` to show all 5 of `env._check_success()`'s
   conditions individually at 4 decimals with their thresholds and an explicit
   PASS/FAIL, plus a final `SUCCESS:` line that calls `env._check_success()`
   directly -- ground truth, not a second copy of the logic that could silently
   drift out of sync with the real check.
4. **Ravi's suggestion**: pair `Backspace` (fail/discard) with an explicit start
   action, rather than every episode starting (and its clock ticking) the instant
   the scene resets. Added an idle/active state machine: `Enter` is now
   contextual -- starts the episode while idle, attempts save while active (same
   as before). All movement/gripper keys are no-ops while idle. Confirmed via a
   scripted check (simulated key events, not real input) that the state machine
   transitions correctly: idle -> W key does nothing -> Enter -> active -> Space
   toggles gripper -> Backspace sets discard.

**Continued same session -- two more real fixes, then the actual 50-episode
collection:**

5. **Plate color -> yellow** (`assets/labware/plate.xml`). The original light
   gray/lavender (`0.85 0.85 0.92`) was genuinely hard to spot against the scene's
   blue-gray floor and teal reader nest. Pure cosmetic change (material rgba only,
   zero physics effect) -- but it's in `scene.xml`'s include chain, so it applies
   automatically to any future recording, scripted or human, without a second
   change. Does NOT retroactively recolor already-recorded image datasets (pixels
   are already baked in).
6. **Pre-grasp alignment feedback.** Ravi: "how do I figure out whether the plate
   is right in between the grippers... otherwise it just bumps into the plate."
   Real geometry problem, not a control-feel issue: the gripper's full 92mm
   opening only clears the plate's 85.48mm short axis by ~3mm per side, and unlike
   the scripted expert (which always re-solves `down_facing_quat` from the plate's
   OWN measured yaw), teleop's yaw is purely human-controlled -- nothing
   auto-aligns it. Added `hand->plate (xy)` distance and `hand yaw vs plate` to
   `_print_status`, deliberately with no fabricated PASS/FAIL threshold (unlike
   the 5 end-state conditions) since the real workable tolerance also depends on
   how straight the subsequent descent is.

**Then: archived the first 4 episodes (renamed, not deleted) and restarted
from episode 1** on the improved build, per Ravi's request, plus swapped the A/D
direction mapping (pure key-remap, zero effect on anything else -- confirmed by
inspection, IK/physics/recording don't know which key triggered a delta).

**A "did the gripper auto-open?" investigation, resolved directly from data, not
guessing:** Ravi noticed the plate reliably released right as he reached position
and asked if some auto-open function existed. Checked the actual code first (no
such function exists -- `gripper_open` only changes via the `Space` key handler)
and then the actual recorded action data for all 4 archived episodes: every
gripper-width value is a clean binary jump between 0.0 and 0.0920, matching
exactly 2 toggles per clean episode (close to grab, open to release) or 4 for one
episode with a quick re-grab -- fully consistent with deliberate manual toggles,
zero evidence of anything automatic. Likely explanation for why it *felt*
automatic: success can trigger (auto-save + reset to the next episode) on the
very next step after opening the gripper, so the whole cascade happens in one
instant.

**Final result: 50/50 real human episodes collected and verified.**
`data/deck_to_reader_human/`: 50 episodes, 22,742 frames, schema matches the
scripted dataset exactly (`action`/`observation.state`/`observation.images.front`
all the same shapes). Re-ran the same gripper-toggle sanity check on a random
sample of 5 from the first 19, then confirmed the full 50 reload correctly --
same clean manual-toggle pattern held throughout, no anomalies at any checkpoint
(19, 30, 50 episodes). Episode-length trend across the full set: 497.9 frames avg
for episodes 0-9, dropping to a stable ~424-436 avg from episode 20 onward and
staying there through the last 10 (433.1 avg) -- a real learning curve with no
end-of-session fatigue or quality drop. Max length 584/600 steps -- comfortably
clear of the truncation cap even at its longest.

**A5 is fully closed**: both the tool (built, iterated through 6 real usability
fixes found only by actually driving it) and the real deliverable (50 verified
human demonstrations) are done. Next real milestone is A6 -- see
`HANDOFF_STATUS.md` for the open questions to resolve before drafting that spec.

## A6 — EC2 render speed test settles local-vs-EC2; scripted-full (300 ep) recorded (2026-12-22)

AWS Service Quota increase (flagged pending since A0/A5) came back **approved to
16 vCPUs** (was 8) -- removes the scheduling constraint on A6's training phase
(4-way parallel now possible instead of 2-way).

**EC2 rendering speed test, resolved the open "local vs EC2" question with real
numbers, not assumption.** Launched an on-demand `g6.xlarge` (Spot capacity
failures again, same as A4 -- switched to on-demand after 4 failed attempts, each
free since billing only starts once an instance is actually running). First
attempt failed trivially: the instance's bootstrap had cloned the repo before
Ravi pushed 17 local commits (including the whole `--with-images` feature) --
`git pull`ed the instance's `/opt/benchpilot` checkout once Ravi pushed, no need
to relaunch. 10-episode timed test: **~13s/episode on EC2 vs ~96s/episode
locally -- a 7.4x speedup.** Decision: record the real 300-episode
`scripted-full` set on EC2 (~65min estimated vs ~8hr locally), not local.

**Hit a real disk-space failure on the full 300-episode run** -- crashed at
episode ~95/300 with `OSError: [Errno 28] No space left on device`. The
`g6.xlarge`'s root EBS volume is only 29GB, and `--with-images` data is large
(~36MB/episode measured). Diagnosed with `du -h -d 2 /`: `/opt/pytorch` (7.5GB,
base Deep Learning AMI's bundled env, separate from our own `uv` venv at
`/opt/benchpilot/.venv`), `/root/.cache` (5.4GB), two `/tmp` dataset dirs (3.4GB
partial scripted-full + 363MB from the render test). **Real gotcha: deleting
`/root/.cache` freed zero disk space.** `uv` installs by hardlinking from its
global wheel cache into each venv rather than copying -- `/root/.cache/uv` and
`/opt/benchpilot/.venv` were sharing inodes for the torch/cuda wheels, so `du`
was attributing the same physical blocks to whichever directory it happened to
scan, and removing one hardlink doesn't free anything while another still
references the same data. Confirmed via `du -h -d1 /opt` before/after: `/opt`
grew by exactly as much as `/root` shrank. Properly freed space by deleting
`/opt/pytorch` instead (confirmed first via `$PATH`, `/etc/environment`,
`/etc/profile.d/`, and `/etc/systemd/system/` greps, plus checking our venv's
own `torch.__file__` -- genuinely unreferenced by anything in this project) --
freed 7.5GB, enough headroom (12GB avail) for the full ~10.8GB dataset. Retried;
**all 300 episodes recorded successfully in 50m27s** (~10.1s/episode, even
faster than the 10-episode sample). Benign `libtorchcodec` load warning in the
log (falls back to `pyav` automatically) -- not a real issue, same as A4.

Downloaded the dataset to `data/deck_to_reader_scripted_full/` (11GB) --
verified: 300 episodes, 151,500 frames, same schema as the human dataset
(action/state/image shapes all match). Terminated the test/record instance
(`i-05ad51f8da4d312d3`), AWS-confirmed `terminated` state. Deleted the old
20-episode white-plate scripted dataset from S3
(`s3://benchpilot-training-326204937163/datasets/deck_to_reader_scripted/`,
Ravi's explicit go-ahead) -- left the `act_scripted_20` checkpoint under
`checkpoints/` in the same bucket untouched, since that's a legitimate A4 proof
artifact, not a plate-color-consistency issue.

**Planned data flow for the rest of A6** (clarified for Ravi, worth recording
here too): datasets are recorded/merged/verified locally, then each of the 4
distinct datasets needed (human-50, scripted-full, mixed-25+25, mixed-50+50--
NOT one single mixed blob) gets uploaded to S3 once as part of building
`run_condition.py`. Each training EC2 instance pulls only the one dataset its
condition needs straight from S3 (using the instance's own IAM role, already
scoped to that bucket from A4) -- avoids relying on the laptop staying connected
during multi-hour/multi-instance training. Checkpoints come back the same way
A4 proved: synced to S3, then also pulled down locally into `checkpoints/` for
`evaluate.py`.

**Built `bench_pilot/experiment/merge_datasets.py` and `eval_baseline.py`**
(both local, no AWS cost). `merge_datasets.py` copies episode slices from two
source datasets into a new `LeRobotDataset` via `get_raw_item()`/`add_frame()`
rather than touching parquet files directly. One real wrinkle: `get_raw_item()`
returns images already converted to a CHW float32/255 tensor (the library's own
"load as tensor" step, applied even with no augmentation transforms set), not
the HWC uint8 numpy array `add_frame()`/`record.py` expect -- converted back
with `.round()` before re-adding (the exact inverse of `evaluate.py`'s own
uint8->float32 conversion for policy input). Verified the round-trip is
bit-exact, not just close, via `tests/test_merge_datasets.py` (builds two tiny
synthetic image-included datasets, merges them, asserts the merged image
array-equals the source). Also added mean-time-to-success reporting to
`evaluate.py` (previously only reported success rate) so `eval_baseline.py`'s
scripted-expert baseline row uses the exact same metric/units as every learned
condition will.

**Ran the real scripted-expert baseline against the full 50 `EVAL_SEEDS`**
(not `EXPERT_TRAIN_SEEDS` -- that would let the baseline peek at seeds the
learned policies never train on): **45/50 = 90.0%, mean time-to-success
16.83s (505 steps)**. Lower than the 95/100 EXPERT_TRAIN_SEEDS gate number --
expected, not a bug: the gate's 95/100 has zero margin to begin with (2 known
open issues, corner-wedging push and actuator-ringing grip loss, explain the
difference), and `EVAL_SEEDS` is a different, non-overlapping 50-seed sample,
so some rate drift between the two seed sets is normal sampling variance on
top of those known issues -- not re-investigated now per A6's explicit
out-of-scope item, since 90% isn't "meaningfully below 95%."

