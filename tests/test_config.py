from pathlib import Path

import pytest
import yaml

from leetcode_eprocess.config import load_config


def write_config(tmp_path: Path, evalues: dict) -> Path:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "test.yaml"
    path.write_text(yaml.safe_dump({"evalues": evalues}), encoding="utf-8")
    return path


def test_scalar_q1_config_is_normalized_to_single_component(tmp_path):
    cfg = load_config(write_config(tmp_path, {"q1": 0.10}))

    assert cfg["evalues"]["q1"] == 0.10
    assert cfg["evalues"]["q1_grid"] == [0.10]
    assert cfg["evalues"]["mixture_weights"] == [1.0]


def test_multi_component_config_is_normalized_and_validated(tmp_path):
    cfg = load_config(
        write_config(
            tmp_path,
            {
                "q0": 0.30,
                "q1_grid": [0.02, 0.05, 0.10, 0.20],
                "mixture_weights": [0.25, 0.25, 0.25, 0.25],
            },
        )
    )

    assert cfg["evalues"]["q1_grid"] == [0.02, 0.05, 0.10, 0.20]
    assert cfg["evalues"]["mixture_weights"] == [0.25, 0.25, 0.25, 0.25]
    assert cfg["evalues"]["q1"] == 0.02


@pytest.mark.parametrize("q1", [0.30, 0.40])
def test_grid_value_must_be_below_q0(tmp_path, q1):
    with pytest.raises(ValueError, match="0 <= q1 < q0"):
        load_config(
            write_config(
                tmp_path,
                {"q0": 0.30, "q1_grid": [q1], "mixture_weights": [1.0]},
            )
        )


@pytest.mark.parametrize("weights", [[1.1, -0.1], [1.0, 0.0]])
def test_mixture_weights_must_be_positive(tmp_path, weights):
    with pytest.raises(ValueError, match="finite and > 0"):
        load_config(
            write_config(
                tmp_path,
                {"q1_grid": [0.05, 0.10], "mixture_weights": weights},
            )
        )


def test_mixture_weights_must_sum_to_one(tmp_path):
    with pytest.raises(ValueError, match="sum to 1"):
        load_config(
            write_config(
                tmp_path,
                {"q1_grid": [0.05, 0.10], "mixture_weights": [0.2, 0.2]},
            )
        )


def test_grid_and_weight_lengths_must_match(tmp_path):
    with pytest.raises(ValueError, match="same length"):
        load_config(
            write_config(
                tmp_path,
                {"q1_grid": [0.05, 0.10], "mixture_weights": [1.0]},
            )
        )


def test_grid_and_weights_must_be_provided_together(tmp_path):
    with pytest.raises(ValueError, match="provided together"):
        load_config(write_config(tmp_path, {"q1_grid": [0.10]}))


@pytest.mark.parametrize(
    ("certification", "message"),
    [
        ({"mode": "invalid"}, "certification.mode"),
        ({"max_draws": 0}, "certification.max_draws"),
        ({"deployed_method": "fixed_q1"}, "certification.deployed_method"),
    ],
)
def test_certification_settings_are_validated(tmp_path, certification, message):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "test.yaml"
    path.write_text(yaml.safe_dump({"certification": certification}), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(path)
