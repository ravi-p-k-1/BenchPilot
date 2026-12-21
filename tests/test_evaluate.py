import torch

from bench_pilot.env import BenchPilotEnv
from bench_pilot.evaluate import DEFAULT_CHECKPOINT, _obs_to_batch, load_policy


def test_policy_produces_a_valid_action():
    """Loads the real checkpoint and runs a single forward pass -- not a full
    episode rollout, just enough to catch shape/API breakage fast. Skips if the
    checkpoint isn't present locally (it's gitignored, not every clone has it)."""
    if not DEFAULT_CHECKPOINT.exists():
        import pytest

        pytest.skip("no local checkpoint to test against")

    policy, preprocessor, postprocessor = load_policy(DEFAULT_CHECKPOINT, "cpu")
    env = BenchPilotEnv(render_images=True)
    obs, info = env.reset(seed=10000)
    frame = env.render()["front"]

    batch = preprocessor(_obs_to_batch(obs, frame, "cpu"))
    assert batch["observation.state"].shape == (1, 8)
    assert batch["observation.images.front"].shape == (1, 3, 240, 320)

    with torch.inference_mode():
        action = policy.select_action(batch)
    action = postprocessor(action)
    action_np = action.to("cpu").numpy().squeeze(0)

    assert action_np.shape == (8,)
    obs2, reward, terminated, truncated, info = env.step(action_np)
    assert obs2.shape == (8,)
