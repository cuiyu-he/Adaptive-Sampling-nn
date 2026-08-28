from adaptive_sampling_nn.config import load_config


def test_config_loads():
    config = load_config("configs/high_freq_1d.yaml")
    assert config["problem"]["case"] == "high_freq"
