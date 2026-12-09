import re

import pytest

import ipfx.lims_queries as lq


@pytest.mark.requires_lims
def test_get_specimen_info_from_lims_by_id():

    specimen_id = 500844783
    result = lq.get_specimen_info_from_lims_by_id(specimen_id)

    assert result == ("Vip-IRES-Cre;Ai14(IVSCC)-226110.03.01.01", 500844779, 500844783)


@pytest.mark.requires_lims
def test_get_nwb_path_from_lims():

    ephys_roi_result = 500844779
    result = lq.get_nwb_path_from_lims(ephys_roi_result)

    assert (
        result
        == "/allen/programs/celltypes/production/mousecelltypes/prod589/Ephys_Roi_Result_500844779/nwb2_Vip-IRES-Cre;Ai14(IVSCC)-226110.03.01.nwb"
    )


@pytest.mark.requires_lims
def test_get_igorh5_path_from_lims():

    ephys_roi_result = 500844779

    result = lq.get_igorh5_path_from_lims(ephys_roi_result)
    assert (
        result
        == "/allen/programs/celltypes/production/mousecelltypes/prod589/Ephys_Roi_Result_500844779/Vip-IRES-Cre;Ai14(IVSCC)-226110.03.01.h5"
    )


@pytest.mark.requires_lims
def test_get_nwb_file_paths_for_specimen_ids():

    result = lq.get_nwb_file_paths_for_specimen_ids([500844783, 500844783])

    assert result == {
        500844783: "/allen/programs/celltypes/production/mousecelltypes/prod589/Ephys_Roi_Result_500844779/nwb2_Vip-IRES-Cre;Ai14(IVSCC)-226110.03.01.nwb"
    }


@pytest.mark.requires_lims
def test_get_nwb_file_paths_for_specimen_ids_empty():

    assert lq.get_nwb_file_paths_for_specimen_ids([]) == {}


@pytest.mark.requires_lims
def test_get_sweep_states_and_tags_for_specimens():

    result = lq.get_sweep_states_and_tags_for_specimens([500844783])

    assert len(result) == 75
    assert result[0] == {
        "specimen_id": 500844783,
        "sweep_number": 0,
        "workflow_state": "unknown",
        "tag_name": None,
    }


NWB2_TYPE_ID = 1016154283
NWB_IGOR_TYPE_ID = 570280085
NWB_TYPE_ID = 475137571

STORAGE_DIR = "/fake/Ephys_Roi_Result_123/"
FILENAMES = {
    NWB2_TYPE_ID: "nwb2_cell.nwb",
    NWB_IGOR_TYPE_ID: "igor_cell.nwb",
    NWB_TYPE_ID: "123.nwb",
}


@pytest.fixture
def fake_lims(monkeypatch):
    """Replace lq.query with a stub backed by an in-memory file table.

    Each test sets `available` to the well-known file type IDs that
    "exist" in LIMS. The stub records which type IDs were queried, in order.
    """
    state = {"available": set(), "queried": []}

    def fake_query(sql, parameters=None):
        match = re.search(r"well_known_file_type_id\s*=\s*(\d+)", sql)
        assert match, "unexpected query: {}".format(sql)
        type_id = int(match.group(1))
        state["queried"].append(type_id)
        if type_id in state["available"]:
            return [{"filename": FILENAMES[type_id], "storage_directory": STORAGE_DIR}]
        return []

    monkeypatch.setattr(lq, "query", fake_query)
    return state


@pytest.mark.parametrize(
    "available, expected_type, expected_queries",
    [
        # NWB2 present: preferred, and no fallback queries are made
        ({NWB2_TYPE_ID, NWB_IGOR_TYPE_ID, NWB_TYPE_ID}, NWB2_TYPE_ID, [NWB2_TYPE_ID]),
        # First fallback: no NWB2, so NWBIgor is used ahead of plain NWB
        (
            {NWB_IGOR_TYPE_ID, NWB_TYPE_ID},
            NWB_IGOR_TYPE_ID,
            [NWB2_TYPE_ID, NWB_IGOR_TYPE_ID],
        ),
        # Second fallback: only the processed NWB file exists
        ({NWB_TYPE_ID}, NWB_TYPE_ID, [NWB2_TYPE_ID, NWB_IGOR_TYPE_ID, NWB_TYPE_ID]),
    ],
    ids=["nwb2-preferred", "fallback-nwbigor", "fallback-nwb"],
)
def test_get_nwb_path_from_lims_fallbacks(
    fake_lims, available, expected_type, expected_queries
):
    fake_lims["available"] = available

    result = lq.get_nwb_path_from_lims(123)

    assert result == STORAGE_DIR + FILENAMES[expected_type]
    assert fake_lims["queried"] == expected_queries


def test_get_nwb_path_from_lims_no_files(fake_lims):
    fake_lims["available"] = set()

    assert lq.get_nwb_path_from_lims(123) is None
    assert fake_lims["queried"] == [NWB2_TYPE_ID, NWB_IGOR_TYPE_ID, NWB_TYPE_ID]
