import numpy as np

from bench_pilot.config import MAX_EPISODE_STEPS
from bench_pilot.env import BenchPilotEnv


def test_reset_returns_correct_obs_shape():
    env = BenchPilotEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,)
    assert info == {"success": False}


def test_reset_is_reproducible_for_a_given_seed():
    env = BenchPilotEnv()
    obs_a, _ = env.reset(seed=42)
    obs_b, _ = env.reset(seed=42)
    np.testing.assert_allclose(obs_a, obs_b)


def test_step_returns_correct_shapes():
    env = BenchPilotEnv()
    obs, _ = env.reset(seed=0)
    action = np.append(obs[:7], env._max_width)

    obs, reward, terminated, truncated, info = env.step(action)

    assert obs.shape == (8,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "success" in info


def test_episode_truncates_at_max_steps_on_a_no_op_policy():
    env = BenchPilotEnv()
    obs, _ = env.reset(seed=0)
    home_action = np.append(obs[:7], env._max_width)

    steps = 0
    terminated, truncated = False, False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, info = env.step(home_action)
        steps += 1

    assert truncated
    assert not terminated
    assert steps == MAX_EPISODE_STEPS
