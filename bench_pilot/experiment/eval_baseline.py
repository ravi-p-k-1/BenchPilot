"""Scripted-expert baseline row for A6's results table.

Deliberately NOT scripts/eval_expert.py's EXPERT_TRAIN_SEEDS gate-check --
that would let the baseline peek at seeds the learned policies never train
on, which wouldn't be a fair comparison. Runs on the same held-out
EVAL_SEEDS every learned condition is judged on, and reports the same
success-rate + mean-time-to-success metric evaluate.py does, in the same
units (seconds, via CONTROL_HZ), so the baseline row lines up directly with
the other 10 in the results table.
"""

from bench_pilot.config import CONTROL_HZ, EVAL_SEEDS
from bench_pilot.env import BenchPilotEnv
from bench_pilot.expert import ScriptedExpert


def run_episode(env: BenchPilotEnv, seed: int) -> tuple[bool, int]:
    obs, info = env.reset(seed=seed)
    expert = ScriptedExpert(env)
    expert.plan()

    terminated, truncated = False, False
    while not (terminated or truncated):
        action = expert.act(obs)
        obs, reward, terminated, truncated, info = env.step(action)

    return bool(info["success"]), env._steps


def run_baseline(seeds: list[int] = EVAL_SEEDS) -> tuple[float, float | None]:
    env = BenchPilotEnv()
    successes = 0
    success_steps = []

    for seed in seeds:
        success, steps = run_episode(env, seed)
        successes += int(success)
        if success:
            success_steps.append(steps)
        print(f"seed {seed}: {'SUCCESS' if success else 'fail'}")

    rate = successes / len(seeds)
    mean_time_s = (sum(success_steps) / len(success_steps)) / CONTROL_HZ if success_steps else None

    print(f"\nsuccess rate: {successes}/{len(seeds)} = {rate:.1%}")
    if mean_time_s is not None:
        print(f"mean time-to-success: {mean_time_s:.2f}s ({sum(success_steps) / len(success_steps):.1f} steps)")
    return rate, mean_time_s


if __name__ == "__main__":
    run_baseline()
