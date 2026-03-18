from pufer_humanoid.regression import run_standing_regression


def test_robot_remains_upright_unsupported() -> None:
    result = run_standing_regression(steps=3000)
    assert result.success
    assert result.min_torso_height > 0.45
    assert result.max_abs_roll < 0.85
    assert result.max_abs_pitch < 0.75
