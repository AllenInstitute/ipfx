from ipfx.bin.validate_experiment import validate_feature_set


def test_validate_feature_set_reports_differences(capsys):
    d1 = {"name": "a", "same_name": "b", "value": 1.0, "same_value": 2.0}
    d2 = {"name": "x", "same_name": "b", "value": 1.5, "same_value": 2.0}

    validate_feature_set(d1.keys(), d1, d2)

    lines = capsys.readouterr().out.splitlines()
    assert lines == ["('name', 'a', 'x')", "('value', 1.0, 1.5)"]
