import json
import os

import pytest

import ipfx.bin.run_chirp_fv_extraction as chirp
import ipfx.bin.run_feature_vector_extraction as fv
import ipfx.bin.run_feature_vector_extraction_flex as flex
import ipfx.script_utils as su

ERROR = {"error": {"type": "dataset", "details": "failed"}}


def test_filter_results():
    used_ids, results, error_set = su.filter_results(
        [1, 2, 3], iter([{"a": 1}, ERROR, {"a": 3}])
    )

    assert used_ids == (1, 3)
    assert results == ({"a": 1}, {"a": 3})
    assert error_set == [{"id": 2, **ERROR}]


def test_filter_results_no_results():
    used_ids, results, error_set = su.filter_results([1, 2], [ERROR, ERROR])

    assert used_ids == ()
    assert results == ()
    assert error_set == [{"id": 1, **ERROR}, {"id": 2, **ERROR}]


def run_chirp(output_dir):
    chirp.run_chirp_feature_vector_extraction(
        output_dir=output_dir,
        output_code="TEMP",
        include_failed_cells=True,
        specimen_ids=[1, 2],
        chirp_stimulus_codes=[],
        run_parallel=False,
    )


def run_fv(output_dir):
    fv.run_feature_vector_extraction(
        output_dir=output_dir,
        data_source="filesystem",
        output_code="TEMP",
        project=None,
        output_file_type="npy",
        sweep_qc_option="none",
        include_failed_cells=True,
        run_parallel=False,
        ap_window_length=0.003,
        ids=[1, 2],
    )


def run_flex(output_dir):
    flex.run_feature_vector_extraction(
        specimen_ids=[1, 2],
        output_dir=output_dir,
        output_code="TEMP",
        sweep_qc_option="none",
        file_list=None,
        sweep_qc_record_df=None,
        manual_fail_sweep_dict={},
        extract_from_ramp=True,
        amp_tolerance=0.0,
        additional_fvs=[],
        extend_durations={},
        ap_waveforms=[],
        needed_amplitudes=[],
        run_parallel=False,
    )


@pytest.mark.parametrize(
    "module, run",
    [(chirp, run_chirp), (fv, run_fv), (flex, run_flex)],
    ids=["chirp", "fv", "flex"],
)
def test_all_specimens_failed(monkeypatch, tmp_path, module, run):
    monkeypatch.setattr(module, "data_for_specimen_id", lambda *args, **kwargs: ERROR)

    run(str(tmp_path))

    with open(os.path.join(tmp_path, "fv_errors_TEMP.json")) as f:
        assert json.load(f) == [{"id": 1, **ERROR}, {"id": 2, **ERROR}]

    assert os.listdir(tmp_path) == ["fv_errors_TEMP.json"]
