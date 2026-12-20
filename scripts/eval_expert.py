"""Gate-check for bench_pilot/expert.py: runs the scripted expert over
EXPERT_TRAIN_SEEDS and reports the success rate. Per CLAUDE.md, this must show
>=95% before record.py is used to record real training data.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bench_pilot.config import EXPERT_TRAIN_SEEDS
from bench_pilot.env import BenchPilotEnv
from bench_pilot.expert import ScriptedExpert


def main() -> None:
    env = BenchPilotEnv()
    successes = 0
    dists = []

    for seed in EXPERT_TRAIN_SEEDS:
        obs, info = env.reset(seed=seed)
        expert = ScriptedExpert(env)
        expert.plan()

        terminated, truncated = False, False
        while not (terminated or truncated):
            action = expert.act(obs)
            obs, reward, terminated, truncated, info = env.step(action)

        plate_pos = env.data.xpos[env._plate_body_id]
        site_pos = env.data.site_xpos[env._reader_site_id]
        dists.append(float(np.linalg.norm(plate_pos[:2] - site_pos[:2])))
        successes += int(info["success"])

    n = len(EXPERT_TRAIN_SEEDS)
    rate = successes / n
    dists_sorted = sorted(dists)
    print(f"success rate: {successes}/{n} = {rate:.1%}")
    print(f"placement distance -- min {dists_sorted[0]:.4f}, "
          f"median {dists_sorted[n // 2]:.4f}, max {dists_sorted[-1]:.4f}")
    print(f"PASSES the >=95% gate" if rate >= 0.95 else "DOES NOT clear the >=95% gate")


if __name__ == "__main__":
    main()
