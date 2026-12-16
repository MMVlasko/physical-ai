"""Тесты переопределения конфига (нужно для уроков 7–8)."""
from types import SimpleNamespace

import pytest

from cfg_overrides import apply_override, coerce_like, parse_assignments


def make_cfg():
    return SimpleNamespace(
        reward_config=SimpleNamespace(
            scales=SimpleNamespace(gripper_box=4.0, box_target=1.0,
                                   robot_target_qpos=1.0),
            tolerances={"gripper": 0.1},
        ),
        impl="jax",
    )


def test_coerce_float_and_int_and_bool():
    assert coerce_like(1.0, "40") == 40.0
    assert isinstance(coerce_like(1.0, "40"), float)
    assert coerce_like(64, "128") == 128
    assert coerce_like(True, "false") is False
    assert coerce_like("jax", "warp") == "warp"


def test_apply_override_nested_attribute():
    cfg = make_cfg()
    old, new = apply_override(cfg, "reward_config.scales.box_target", "40")
    assert (old, new) == (1.0, 40.0)
    assert cfg.reward_config.scales.box_target == 40.0


def test_apply_override_dict_leaf():
    cfg = make_cfg()
    apply_override(cfg, "reward_config.tolerances.gripper", "0.25")
    assert cfg.reward_config.tolerances["gripper"] == 0.25


def test_parse_assignments_prefix():
    got = parse_assignments(["box_target=40"], prefix="reward_config.scales.")
    assert got == [("reward_config.scales.box_target", "40")]


def test_parse_assignments_rejects_bad_syntax():
    with pytest.raises(ValueError):
        parse_assignments(["box_target"])
