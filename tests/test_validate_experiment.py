import logging

import pytest

from ipfx.bin.validate_experiment import validate_feature_set, validate_run_completion


def test_validate_feature_set_reports_differences(capsys):
    d1 = {"name": "a", "same_name": "b", "value": 1.0, "same_value": 2.0}
    d2 = {"name": "x", "same_name": "b", "value": 1.5, "same_value": 2.0}

    validate_feature_set(d1.keys(), d1, d2)

    lines = capsys.readouterr().out.splitlines()
    assert lines == ["('name', 'a', 'x')", "('value', 1.0, 1.5)"]


@pytest.mark.parametrize(
    "output_exists, message", [(True, "run completed"), (False, "run failed")]
)
def test_validate_run_completion(tmp_path, caplog, output_exists, message):
    output_json = tmp_path / "output.json"
    if output_exists:
        output_json.write_text("{}")

    with caplog.at_level(logging.INFO):
        validate_run_completion(str(tmp_path / "input.json"), str(output_json))

    assert caplog.messages == [message]
