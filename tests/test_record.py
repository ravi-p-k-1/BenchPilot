from lerobot.datasets.lerobot_dataset import LeRobotDataset

from bench_pilot.record import record_dataset


def test_recorded_dataset_reloads(tmp_path):
    root = tmp_path / "benchpilot_test_record_smoke"
    record_dataset(episodes=2, seed_start=100, repo_id="benchpilot/test_smoke", root=root)

    reloaded = LeRobotDataset(repo_id="benchpilot/test_smoke", root=root)
    assert reloaded.num_episodes == 2
    assert reloaded.num_frames == len(reloaded)
    assert len(reloaded) > 0

    frame = reloaded[0]
    assert frame["action"].shape == (8,)
    assert frame["observation.state"].shape == (8,)


def test_recorded_dataset_with_images_reloads(tmp_path):
    root = tmp_path / "benchpilot_test_record_images_smoke"
    record_dataset(
        episodes=1, seed_start=100, repo_id="benchpilot/test_smoke_images", root=root, with_images=True
    )

    reloaded = LeRobotDataset(repo_id="benchpilot/test_smoke_images", root=root)
    assert reloaded.num_episodes == 1

    frame = reloaded[0]
    assert frame["observation.images.front"].shape == (3, 240, 320)  # channel-first after decode
