from bench_pilot import config


def test_eval_seeds_fixed_and_held_out():
    assert len(config.EVAL_SEEDS) == 50
    assert config.EVAL_SEEDS == list(range(10_000, 10_050))


def test_image_size_matches_locked_decision():
    assert (config.IMG_H, config.IMG_W) == (240, 320)


def test_render_backend_set_by_a1():
    assert config.RENDER_BACKEND == "glfw"
    assert config.HEADLESS_RENDER_BACKEND == "egl"


def test_images_not_recorded_locally_per_a2_fps_recheck():
    assert config.RECORD_IMAGES_LOCALLY is False
