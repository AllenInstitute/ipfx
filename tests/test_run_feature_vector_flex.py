import copy
import functools
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
import pytest

import ipfx.bin.run_feature_vector_extraction_flex as flex
import ipfx.feature_vectors as fv
import ipfx.script_utils as su
from ipfx.dataset.create import create_ephys_data_set

TESTS_DIR = os.path.dirname(os.path.realpath(__file__))
TEST_DATA_DIR = os.path.join(TESTS_DIR, "data")

SPECIMEN_A = 500844783
SPECIMEN_B = 509604672
MISSING_SPECIMEN = 123456789

FILE_LIST = {
    SPECIMEN_A: os.path.join(
        TEST_DATA_DIR, "Vip-IRES-Cre;Ai14(IVSCC)-226110.03.01.nwb"
    ),
    SPECIMEN_B: os.path.join(
        TEST_DATA_DIR, "Vip-IRES-Cre;Ai14(IVSCC)-236654.04.02.nwb"
    ),
}

DEFAULT_AP_WAVEFORMS = {
    "ssq": {"use": True, "duration": 0.003},
    "lsq": {"use": True, "duration": 0.003},
    "ramp": {"use": True, "duration": 0.003},
}
DEFAULT_EXTEND_DURATIONS = {
    "step_subthresh": {"before": 0.2, "after": 0.2},
    "subthresh_norm": {"before": 0.2, "after": 0.2},
}

BASE_KEYS = {
    "id",
    "step_subthresh",
    "subthresh_norm",
    "subthresh_depol_norm",
    "isi_shape",
    "first_ap_v",
    "first_ap_dv",
    "long_squares_data_info",
    "psth",
    "inst_freq",
    "spiking_upstroke_downstroke_ratio",
    "spiking_peak_v",
    "spiking_fast_trough_v",
    "spiking_threshold_v",
    "spiking_width",
}

# 3 ms AP window at the 50 kHz target sampling rate
AP_V_LEN_PER_STIM = 150
AP_DV_LEN_PER_STIM = 149

QC_COLUMNS = ["specimen_id", "sweep_number", "workflow_state", "tag_name"]


def empty_qc_record():
    return pd.DataFrame(columns=QC_COLUMNS)


def run_specimen(specimen_id=SPECIMEN_A, **overrides):
    kwargs = dict(
        sweep_qc_option="none",
        sweep_qc_record=empty_qc_record(),
        file_list=FILE_LIST,
        ap_waveforms=copy.deepcopy(DEFAULT_AP_WAVEFORMS),
        extend_durations=copy.deepcopy(DEFAULT_EXTEND_DURATIONS),
        extract_from_ramp=True,
        additional_fvs=[],
        amp_tolerance=4.0,
    )
    kwargs.update(overrides)
    return flex.data_for_specimen_id(specimen_id, **kwargs)


def spy(monkeypatch, module, name):
    """Wrap module.name so calls are recorded but still run the real code"""
    original = getattr(module, name)
    calls = []

    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, wrapper)
    return calls


def raise_runtime_error(*args, **kwargs):
    raise RuntimeError("injected failure")


# Reading an NWB file takes a large part of each extraction. Load each file
# only once: data_for_specimen_id only reads from the data set, and every
# sweep is built from freshly copied arrays.
cached_create_ephys_data_set = functools.cache(create_ephys_data_set)


@pytest.fixture(scope="module", autouse=True)
def reuse_data_sets():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(flex, "create_ephys_data_set", cached_create_ephys_data_set)
        yield


@pytest.fixture(scope="module")
def default_result():
    return run_specimen()


@pytest.fixture(scope="module")
def categorized_sweeps():
    data_set = cached_create_ephys_data_set(nwb_file=FILE_LIST[SPECIMEN_A])
    ontology = data_set.ontology
    return {
        stim: su.categorize_iclamp_sweeps(
            data_set,
            names,
            sweep_qc_record=empty_qc_record(),
            sweep_qc_option="none",
            specimen_id=SPECIMEN_A,
        ).tolist()
        for stim, names in [
            ("lsq", ontology.long_square_names),
            ("ssq", ontology.short_square_names),
            ("ramp", ontology.ramp_names),
        ]
    }


@pytest.fixture
def specimen_id_file(tmp_path):
    path = tmp_path / "specimen_ids.txt"
    path.write_text(f"{SPECIMEN_A}\n{SPECIMEN_B}\n")
    return str(path)


# --- Input schema ---


def test_schema_defaults(specimen_id_file):
    args = flex.CollectFeatureVectorParameters().load(
        {"specimen_id_file": specimen_id_file}
    )

    assert args["output_code"] == "test"
    assert args["nwb_path_file"] is None
    assert args["sweep_qc_record_file"] is None
    assert args["manual_fail_sweep_file"] is None
    assert args["sweep_qc_option"] == "none"
    assert args["extract_from_ramp"] is True
    assert args["amp_tolerance"] == 4.0
    assert args["additional_fvs"] == []
    assert args["needed_amplitudes"] is None
    assert args["run_parallel"] is True
    assert args["extend_durations"] == DEFAULT_EXTEND_DURATIONS
    assert args["ap_waveforms"] == DEFAULT_AP_WAVEFORMS


def test_schema_partial_nested_overrides_keep_other_defaults(specimen_id_file):
    args = flex.CollectFeatureVectorParameters().load(
        {
            "specimen_id_file": specimen_id_file,
            "ap_waveforms": {"ssq": {"use": False}, "lsq": {"duration": 0.005}},
            "extend_durations": {"step_subthresh": {"before": 0.1}},
        }
    )

    assert args["ap_waveforms"] == {
        "ssq": {"use": False, "duration": 0.003},
        "lsq": {"use": True, "duration": 0.005},
        "ramp": {"use": True, "duration": 0.003},
    }
    assert args["extend_durations"] == {
        "step_subthresh": {"before": 0.1, "after": 0.2},
        "subthresh_norm": {"before": 0.2, "after": 0.2},
    }


# --- data_for_specimen_id: successful extraction ---


def test_default_result_contents(default_result):
    assert "error" not in default_result
    assert set(default_result.keys()) == BASE_KEYS
    assert default_result["id"] == [SPECIMEN_A]

    assert default_result["long_squares_data_info"] == {
        "rheobase_i": 90,
        "amplitudes_with_data": [0, 20, 40, 60, 80],
    }

    expected_lengths = {
        "step_subthresh": 700,  # 5 amplitudes x (1 s step + 0.4 s extension) / 10 ms
        "subthresh_norm": 140,
        "subthresh_depol_norm": 140,
        "isi_shape": 100,
        "first_ap_v": 3 * AP_V_LEN_PER_STIM,
        "first_ap_dv": 3 * AP_DV_LEN_PER_STIM,
        "psth": 200,
        "inst_freq": 500,
    }
    for key, length in expected_lengths.items():
        assert len(default_result[key]) == length, key
    for key in BASE_KEYS:
        if key.startswith("spiking_"):
            assert len(default_result[key]) == 500, key
    assert np.all(np.isfinite(default_result["first_ap_v"]))


def test_subthresh_rebound_added_on_request(default_result):
    result = run_specimen(additional_fvs=["subthresh_rebound"])

    assert set(result.keys()) == BASE_KEYS | {"subthresh_rebound"}
    assert len(result["subthresh_rebound"]) == 15
    for key in BASE_KEYS - {"long_squares_data_info", "id"}:
        assert np.allclose(result[key], default_result[key], equal_nan=True), key


@pytest.mark.parametrize(
    "used",
    [
        ("lsq",),
        ("ssq", "lsq"),
        ("lsq", "ramp"),
    ],
)
def test_ap_waveform_stimuli_selection(default_result, used):
    ap_waveforms = copy.deepcopy(DEFAULT_AP_WAVEFORMS)
    for stim in ap_waveforms:
        ap_waveforms[stim]["use"] = stim in used

    result = run_specimen(ap_waveforms=ap_waveforms)

    assert len(result["first_ap_v"]) == len(used) * AP_V_LEN_PER_STIM
    assert len(result["first_ap_dv"]) == len(used) * AP_DV_LEN_PER_STIM
    # Waveforms are concatenated in ssq, lsq, ramp order
    order = [s for s in ("ssq", "lsq", "ramp") if s in used]
    for i, stim in enumerate(order):
        j = ["ssq", "lsq", "ramp"].index(stim)
        assert np.allclose(
            result["first_ap_v"][i * AP_V_LEN_PER_STIM : (i + 1) * AP_V_LEN_PER_STIM],
            default_result["first_ap_v"][
                j * AP_V_LEN_PER_STIM : (j + 1) * AP_V_LEN_PER_STIM
            ],
        )


def test_ap_waveform_duration(default_result):
    ap_waveforms = copy.deepcopy(DEFAULT_AP_WAVEFORMS)
    ap_waveforms["lsq"]["duration"] = 0.002

    result = run_specimen(ap_waveforms=ap_waveforms)

    assert len(result["first_ap_v"]) == 2 * AP_V_LEN_PER_STIM + 100
    assert len(result["first_ap_dv"]) == 2 * AP_DV_LEN_PER_STIM + 99


def test_extract_from_ramp_false_skips_ramp(monkeypatch, default_result):
    monkeypatch.setattr(su, "preprocess_ramp_sweeps", raise_runtime_error)

    result = run_specimen(extract_from_ramp=False)

    assert "error" not in result
    assert len(result["first_ap_v"]) == 2 * AP_V_LEN_PER_STIM
    assert np.allclose(
        result["first_ap_v"], default_result["first_ap_v"][: 2 * AP_V_LEN_PER_STIM]
    )


def test_extend_durations(default_result):
    extend_durations = {
        "step_subthresh": {"before": 0.1, "after": 0.1},
        "subthresh_norm": {"before": 0.05, "after": 0.05},
    }

    result = run_specimen(extend_durations=extend_durations)

    assert len(result["step_subthresh"]) == 5 * 120
    assert len(result["subthresh_norm"]) == 110
    assert np.allclose(result["isi_shape"], default_result["isi_shape"])


def test_needed_amplitudes_missing_fails_specimen():
    # Specimen A has no data at +10 pA above rheobase
    result = run_specimen(needed_amplitudes=[10])

    assert result["specimen_id"] == SPECIMEN_A
    assert result["error"]["type"] == "processing"


def test_needed_amplitudes_present_succeeds():
    result = run_specimen(needed_amplitudes=[0, 20])

    assert "error" not in result


# --- data_for_specimen_id: sweep selection ---


def test_manual_fail_sweeps_removed(monkeypatch, categorized_sweeps):
    failed = {stim: categorized_sweeps[stim][0] for stim in ("lsq", "ssq", "ramp")}
    calls = {
        "lsq": spy(monkeypatch, su, "preprocess_long_square_sweeps"),
        "ssq": spy(monkeypatch, su, "preprocess_short_square_sweeps"),
        "ramp": spy(monkeypatch, su, "preprocess_ramp_sweeps"),
    }

    run_specimen(manual_fail_sweeps={SPECIMEN_A: list(failed.values())})

    for stim, stim_calls in calls.items():
        assert len(stim_calls) == 1
        used_sweeps = list(stim_calls[0][0][1])
        expected = [sn for sn in categorized_sweeps[stim] if sn != failed[stim]]
        assert used_sweeps == expected, stim


def test_manual_fail_sweeps_for_other_specimen_ignored(monkeypatch, categorized_sweeps):
    calls = spy(monkeypatch, su, "preprocess_long_square_sweeps")

    run_specimen(manual_fail_sweeps={SPECIMEN_B: categorized_sweeps["lsq"]})

    assert list(calls[0][0][1]) == categorized_sweeps["lsq"]


# Failure tags for specimen A long square sweeps. The file has no RMS thresholds
# in its lab notebook, so the defaults apply (0.07 mV pre/post, 0.5 mV slow).
# Recalculated noise: sweep 19 has 0.61 mV slow noise (fails again),
# sweep 20 has 0.04/0.04/0.29 mV pre/post/slow noise (now passes).
QC_FAILED_LSQ_TAGS = {
    18: "Vm delta out of range",
    19: "slow noise rms above threshold",
    20: "pre-noise rms above threshold",
    21: "Seal resistance out of range",
}


@pytest.mark.parametrize(
    "sweep_qc_option, excluded",
    [
        ("passed-only", {18, 19, 20, 21}),
        ("passed-except-delta-vm", {19, 20, 21}),
        ("passed-except-delta-vm-and-rms", {19, 21}),
    ],
)
def test_sweep_qc_options(monkeypatch, categorized_sweeps, sweep_qc_option, excluded):
    all_sweeps = (
        categorized_sweeps["lsq"]
        + categorized_sweeps["ssq"]
        + categorized_sweeps["ramp"]
    )
    qc_record = pd.DataFrame(
        {
            "specimen_id": SPECIMEN_A,
            "sweep_number": all_sweeps,
            "workflow_state": [
                "auto_failed" if sn in QC_FAILED_LSQ_TAGS else "auto_passed"
                for sn in all_sweeps
            ],
            "tag_name": [QC_FAILED_LSQ_TAGS.get(sn, "None") for sn in all_sweeps],
        }
    )
    calls = spy(monkeypatch, su, "preprocess_long_square_sweeps")

    result = run_specimen(sweep_qc_option=sweep_qc_option, sweep_qc_record=qc_record)

    assert "error" not in result
    assert list(calls[0][0][1]) == [
        sn for sn in categorized_sweeps["lsq"] if sn not in excluded
    ]


# --- data_for_specimen_id: ISI shape fallback ---


def test_isi_shape_retries_with_next_sweep(monkeypatch, default_result):
    original_isi_shape = fv.isi_shape
    isi_calls = []

    def isi_shape_failing_first(sweep, *args, **kwargs):
        isi_calls.append(sweep.sweep_number)
        if len(isi_calls) == 1:
            return None
        return original_isi_shape(sweep, *args, **kwargs)

    monkeypatch.setattr(fv, "isi_shape", isi_shape_failing_first)
    identify_calls = spy(monkeypatch, fv, "identify_sweep_for_isi_shape")

    result = run_specimen()

    assert "error" not in result
    assert len(isi_calls) == 2
    assert isi_calls[0] != isi_calls[1]
    assert identify_calls[1][1]["exclude_sweep_numbers"] == [isi_calls[0]]
    assert len(result["isi_shape"]) == len(default_result["isi_shape"])


def test_isi_shape_never_found_returns_processing_error(monkeypatch):
    monkeypatch.setattr(fv, "isi_shape", lambda *args, **kwargs: None)

    result = run_specimen()

    assert result["specimen_id"] == SPECIMEN_A
    assert result["error"]["type"] == "processing"


# --- data_for_specimen_id: error handling ---


def test_missing_nwb_path_returns_data_set_error():
    result = run_specimen(specimen_id=MISSING_SPECIMEN)

    assert result["specimen_id"] == MISSING_SPECIMEN
    assert result["error"]["type"] == "data_set"
    assert "KeyError" in result["error"]["details"]


def test_unreadable_nwb_returns_data_set_error(tmp_path):
    bad_file = tmp_path / "not_an_nwb.nwb"
    bad_file.write_text("not an nwb file")

    result = run_specimen(file_list={SPECIMEN_A: str(bad_file)})

    assert result["specimen_id"] == SPECIMEN_A
    assert result["error"]["type"] == "data_set"


@pytest.mark.parametrize(
    "failing_function",
    [
        "preprocess_long_square_sweeps",
        "preprocess_short_square_sweeps",
        "preprocess_ramp_sweeps",
    ],
)
def test_sweep_preprocessing_errors(monkeypatch, failing_function):
    monkeypatch.setattr(su, failing_function, raise_runtime_error)

    result = run_specimen()

    assert set(result.keys()) == {"error", "specimen_id"}
    assert result["specimen_id"] == SPECIMEN_A
    assert result["error"]["type"] == "sweep_table"
    assert "injected failure" in result["error"]["details"]


def test_feature_calculation_error(monkeypatch):
    monkeypatch.setattr(fv, "step_subthreshold", raise_runtime_error)

    result = run_specimen()

    assert set(result.keys()) == {"error", "specimen_id"}
    assert result["specimen_id"] == SPECIMEN_A
    assert result["error"]["type"] == "processing"
    assert "injected failure" in result["error"]["details"]


# --- run_feature_vector_extraction ---


def run_extraction(output_dir, specimen_ids, run_parallel=False, **overrides):
    kwargs = dict(
        specimen_ids=specimen_ids,
        output_dir=str(output_dir),
        output_code="TEST",
        sweep_qc_option="none",
        file_list=FILE_LIST,
        sweep_qc_record_df=empty_qc_record(),
        manual_fail_sweep_dict=None,
        extract_from_ramp=True,
        amp_tolerance=4.0,
        additional_fvs=[],
        extend_durations=copy.deepcopy(DEFAULT_EXTEND_DURATIONS),
        ap_waveforms=copy.deepcopy(DEFAULT_AP_WAVEFORMS),
        needed_amplitudes=None,
        run_parallel=run_parallel,
    )
    kwargs.update(overrides)
    flex.run_feature_vector_extraction(**kwargs)


def read_outputs(output_dir, output_code="TEST"):
    with h5py.File(os.path.join(output_dir, f"fv_{output_code}.h5"), "r") as h5:
        h5_data = {k: h5[k][...] for k in h5.keys()}
    with open(os.path.join(output_dir, f"fv_errors_{output_code}.json")) as f:
        errors = json.load(f)
    with open(
        os.path.join(output_dir, f"fv_amplitudes_with_data_{output_code}.json")
    ) as f:
        amplitudes = json.load(f)
    return h5_data, errors, amplitudes


@pytest.fixture(scope="module")
def serial_outputs(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("flex_serial")
    run_extraction(output_dir, [SPECIMEN_A, MISSING_SPECIMEN, SPECIMEN_B])
    return read_outputs(output_dir)


def test_extraction_writes_h5_for_successful_specimens(serial_outputs, default_result):
    h5_data, _, _ = serial_outputs

    assert set(h5_data.keys()) == (BASE_KEYS - {"long_squares_data_info"}) | {"ids"}
    assert h5_data["ids"].tolist() == [SPECIMEN_A, SPECIMEN_B]
    assert h5_data["id"].ravel().tolist() == [SPECIMEN_A, SPECIMEN_B]
    for key in BASE_KEYS - {"long_squares_data_info", "id"}:
        assert h5_data[key].shape == (2, len(default_result[key])), key
        assert np.allclose(h5_data[key][0], default_result[key], equal_nan=True), key


def test_extraction_writes_errors_json(serial_outputs):
    _, errors, _ = serial_outputs

    assert len(errors) == 1
    assert errors[0]["specimen_id"] == MISSING_SPECIMEN
    assert errors[0]["error"]["type"] == "data_set"


def test_extraction_writes_amplitudes_json(serial_outputs):
    _, _, amplitudes = serial_outputs

    assert amplitudes == {
        str(SPECIMEN_A): {
            "rheobase_i": 90,
            "amplitudes_with_data": [0, 20, 40, 60, 80],
        },
        str(SPECIMEN_B): {
            "rheobase_i": 80,
            "amplitudes_with_data": [0, 10, 30, 50, 70, 90],
        },
    }


def test_parallel_extraction_matches_serial(tmp_path, serial_outputs):
    run_extraction(
        tmp_path, [SPECIMEN_A, MISSING_SPECIMEN, SPECIMEN_B], run_parallel=True
    )
    h5_data, errors, amplitudes = read_outputs(tmp_path)
    serial_h5, serial_errors, serial_amplitudes = serial_outputs

    assert set(h5_data.keys()) == set(serial_h5.keys())
    for key in h5_data:
        assert np.allclose(h5_data[key], serial_h5[key], equal_nan=True), key
    assert [e["specimen_id"] for e in errors] == [
        e["specimen_id"] for e in serial_errors
    ]
    assert amplitudes == serial_amplitudes


@pytest.mark.parametrize("cpu_count", [1, None])
def test_parallel_extraction_with_few_cpus(tmp_path, monkeypatch, cpu_count):
    monkeypatch.setattr(os, "cpu_count", lambda: cpu_count)

    run_extraction(tmp_path, [MISSING_SPECIMEN], run_parallel=True)

    with open(os.path.join(tmp_path, "fv_errors_TEST.json")) as f:
        errors = json.load(f)
    assert [e["specimen_id"] for e in errors] == [MISSING_SPECIMEN]


def test_extraction_feature_error_drops_only_that_specimen(tmp_path, monkeypatch):
    original_rebound = fv.subthresh_rebound
    rebound_calls = []

    def rebound_only_first(*args, **kwargs):
        rebound_calls.append(1)
        if len(rebound_calls) > 1:
            raise RuntimeError("injected failure")
        return original_rebound(*args, **kwargs)

    monkeypatch.setattr(fv, "subthresh_rebound", rebound_only_first)

    run_extraction(
        tmp_path, [SPECIMEN_A, SPECIMEN_B], additional_fvs=["subthresh_rebound"]
    )
    h5_data, errors, _ = read_outputs(tmp_path)

    assert h5_data["ids"].tolist() == [SPECIMEN_A]
    assert h5_data["subthresh_rebound"].shape == (1, 15)
    assert [e["specimen_id"] for e in errors] == [SPECIMEN_B]


def test_extraction_with_all_specimens_failing_writes_only_errors(tmp_path):
    other_missing_specimen = MISSING_SPECIMEN + 1

    run_extraction(tmp_path, [MISSING_SPECIMEN, other_missing_specimen])

    with open(os.path.join(tmp_path, "fv_errors_TEST.json")) as f:
        errors = json.load(f)
    assert [e["specimen_id"] for e in errors] == [
        MISSING_SPECIMEN,
        other_missing_specimen,
    ]
    assert sorted(os.listdir(tmp_path)) == ["fv_errors_TEST.json"]


# --- main ---


@pytest.fixture
def captured_run(monkeypatch):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(flex, "run_feature_vector_extraction", fake_run)
    return captured


def fail_if_called(*args, **kwargs):
    raise AssertionError("LIMS should not be queried")


def test_main_with_input_files(tmp_path, specimen_id_file, captured_run, monkeypatch):
    monkeypatch.setattr(flex.lq, "get_nwb_file_paths_for_specimen_ids", fail_if_called)
    monkeypatch.setattr(
        flex.lq, "get_sweep_states_and_tags_for_specimens", fail_if_called
    )

    nwb_path_file = tmp_path / "nwb_paths.json"
    nwb_path_file.write_text(json.dumps({str(k): v for k, v in FILE_LIST.items()}))

    qc_file = tmp_path / "sweep_qc.csv"
    pd.DataFrame(
        {
            "specimen_id": [SPECIMEN_A, SPECIMEN_A],
            "sweep_number": [10, 11],
            "workflow_state": ["auto_passed", "auto_failed"],
            "tag_name": [None, "Vm delta out of range"],
        }
    ).to_csv(qc_file)

    manual_fail_file = tmp_path / "manual_fail.csv"
    pd.DataFrame(
        {
            "specimen_id": [SPECIMEN_A, SPECIMEN_A, SPECIMEN_B],
            "sweep_number": [5, 7, 9],
        }
    ).to_csv(manual_fail_file, index=False)

    args = flex.CollectFeatureVectorParameters().load(
        {
            "specimen_id_file": specimen_id_file,
            "nwb_path_file": str(nwb_path_file),
            "sweep_qc_record_file": str(qc_file),
            "manual_fail_sweep_file": str(manual_fail_file),
            "output_dir": str(tmp_path),
            "output_code": "MAIN",
            "sweep_qc_option": "passed-only",
            "extract_from_ramp": False,
            "amp_tolerance": 2.0,
            "additional_fvs": ["subthresh_rebound"],
            "needed_amplitudes": [0, 20],
            "run_parallel": False,
        }
    )
    flex.main(args)

    assert captured_run["specimen_ids"] == [SPECIMEN_A, SPECIMEN_B]
    assert captured_run["file_list"] == FILE_LIST
    assert captured_run["sweep_qc_record_df"]["tag_name"].tolist() == [
        "None",
        "Vm delta out of range",
    ]
    assert captured_run["sweep_qc_record_df"]["sweep_number"].tolist() == [10, 11]
    assert captured_run["manual_fail_sweep_dict"] == {
        SPECIMEN_A: [5, 7],
        SPECIMEN_B: [9],
    }
    assert captured_run["output_dir"] == str(tmp_path)
    assert captured_run["output_code"] == "MAIN"
    assert captured_run["sweep_qc_option"] == "passed-only"
    assert captured_run["extract_from_ramp"] is False
    assert captured_run["amp_tolerance"] == 2.0
    assert captured_run["additional_fvs"] == ["subthresh_rebound"]
    assert captured_run["needed_amplitudes"] == [0, 20]
    assert captured_run["run_parallel"] is False
    assert captured_run["extend_durations"] == DEFAULT_EXTEND_DURATIONS
    assert captured_run["ap_waveforms"] == DEFAULT_AP_WAVEFORMS


def test_main_queries_lims_when_files_not_given(
    tmp_path, specimen_id_file, captured_run, monkeypatch
):
    lims_calls = {}

    def fake_nwb_paths(ids):
        lims_calls["nwb"] = ids
        return FILE_LIST

    def fake_sweep_states(ids):
        lims_calls["qc"] = ids
        return [
            {
                "specimen_id": SPECIMEN_A,
                "sweep_number": 1,
                "workflow_state": "auto_passed",
                "tag_name": None,
            },
            {
                "specimen_id": SPECIMEN_B,
                "sweep_number": 2,
                "workflow_state": "auto_failed",
                "tag_name": "Vm delta out of range",
            },
        ]

    monkeypatch.setattr(flex.lq, "get_nwb_file_paths_for_specimen_ids", fake_nwb_paths)
    monkeypatch.setattr(
        flex.lq, "get_sweep_states_and_tags_for_specimens", fake_sweep_states
    )

    args = flex.CollectFeatureVectorParameters().load(
        {
            "specimen_id_file": specimen_id_file,
            "output_dir": str(tmp_path),
        }
    )
    flex.main(args)

    assert lims_calls == {
        "nwb": [SPECIMEN_A, SPECIMEN_B],
        "qc": [SPECIMEN_A, SPECIMEN_B],
    }
    assert captured_run["file_list"] == FILE_LIST
    assert captured_run["sweep_qc_record_df"]["tag_name"].tolist() == [
        "None",
        "Vm delta out of range",
    ]
    assert captured_run["manual_fail_sweep_dict"] is None


def test_main_single_specimen_id(tmp_path, captured_run, monkeypatch):
    monkeypatch.setattr(
        flex.lq, "get_nwb_file_paths_for_specimen_ids", lambda ids: FILE_LIST
    )
    monkeypatch.setattr(
        flex.lq,
        "get_sweep_states_and_tags_for_specimens",
        lambda ids: pd.DataFrame(columns=QC_COLUMNS),
    )
    id_file = tmp_path / "one_id.txt"
    id_file.write_text(f"{SPECIMEN_A}\n")

    args = flex.CollectFeatureVectorParameters().load(
        {
            "specimen_id_file": str(id_file),
            "output_dir": str(tmp_path),
        }
    )
    flex.main(args)

    assert captured_run["specimen_ids"] == [SPECIMEN_A]


# --- Command line ---


def test_command_line_end_to_end(tmp_path):
    id_file = tmp_path / "specimen_ids.txt"
    id_file.write_text(f"{SPECIMEN_A}\n")
    nwb_path_file = tmp_path / "nwb_paths.json"
    nwb_path_file.write_text(json.dumps({str(SPECIMEN_A): FILE_LIST[SPECIMEN_A]}))
    qc_file = tmp_path / "sweep_qc.csv"
    pd.DataFrame(columns=QC_COLUMNS).to_csv(qc_file)
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ipfx.bin.run_feature_vector_extraction_flex",
            "--specimen_id_file",
            str(id_file),
            "--nwb_path_file",
            str(nwb_path_file),
            "--sweep_qc_record_file",
            str(qc_file),
            "--output_dir",
            str(output_dir),
            "--output_code",
            "CLI",
            "--run_parallel",
            "False",
            "--additional_fvs",
            "['subthresh_rebound']",
            "--ap_waveforms.ramp.use",
            "False",
        ],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(TESTS_DIR),
    )
    assert completed.returncode == 0, completed.stderr

    h5_data, errors, amplitudes = read_outputs(str(output_dir), "CLI")
    assert h5_data["ids"].tolist() == [SPECIMEN_A]
    assert h5_data["subthresh_rebound"].shape == (1, 15)
    assert h5_data["first_ap_v"].shape == (1, 2 * AP_V_LEN_PER_STIM)
    assert errors == []
    assert list(amplitudes.keys()) == [str(SPECIMEN_A)]
