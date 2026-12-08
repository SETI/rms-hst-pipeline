##########################################################################################
# tests/test_citation_from_observations.py
#
# Tests for the citation info that comes from MAST's observation records, the fallback for
# programs with no proposal files and an empty MAST proposal search page.
##########################################################################################

import json

import pytest
from astropy.table import Table

from hst_pipeline.citations import Citation_Information
from hst_pipeline.citations.citation_information_from_mast import (
    CYCLE_1_START_MJD,
    citation_information_from_observations,
    cycle_of_observations,
    summarize_observations,
    write_observation_summary,
)

# What MAST's observation records give for the programs whose proposal pages are empty
SUMMARIES = {
    3064: ('GO/DD', 'Weaver, Harold A.', 'HST OBSERVATIONS OF COMET LEVY (1990C)',
           48161.4),
    4113: ('GTO/OS', 'Caldwell, John J.',
           'AURORAL IMAGING OF JUPITER WITH THE FOC CYCLE 2/FEBRUARY-MARCH 1993', 49178.1),
    4548: ('GO', 'Noll, Keith S.',
           'SEARCH FOR EVIDENCE OF ACTIVE ICE VOLCANISM ON EUROPA CYCLE3 - HIGH', 49185.6),
    4600: ('GO', 'Clarke, John T.',
           'FUV SPECTROSCOPY OF IOS SO2 ATMOSPHERE AND SURFACE -- CYCLE 3 HIGH', 49200.9),
    # Neither title nor dates give the cycle; it comes from CYCLE_OVERRIDES
    2957: ('GO/DD', 'Stern, S. Alan', 'HIGH RESOLUTION UV SPECTROSCOPY OF TRITON',
           48559.1),
}


def _summary(propno):
    (proposal_type, pi, title, mjd) = SUMMARIES[propno]
    return {'proposal_id': propno, 'proposal_type': proposal_type, 'proposal_pi': pi,
            'obs_title': title, 'last_observation_mjd': mjd}


def _write(tmp_path, summary):
    path = tmp_path / f"{summary['proposal_id']:05d}-mast-observations.json"
    write_observation_summary(summary, str(path))
    return str(path)


@pytest.mark.parametrize('propno,title,cycle,description', [
    (3064, 'HST Observations of Comet Levy (1990C)', 0,
     'Harold A. Weaver, "HST Observations of Comet Levy (1990C)", '
     'HST Cycle 0 Program 3064, 1991.'),
    (4113, 'Auroral Imaging of Jupiter with the FOC Cycle 2/February-March 1993', 2,
     'John J. Caldwell, "Auroral Imaging of Jupiter with the FOC Cycle 2/February-March '
     '1993", HST Program 4113, 1993.'),
    (4548, 'Search for Evidence of Active Ice Volcanism on Europa Cycle 3', 3,
     'Keith S. Noll, "Search for Evidence of Active Ice Volcanism on Europa Cycle 3", '
     'HST Program 4548, 1993.'),
    (4600, 'FUV Spectroscopy of Ios SO2 Atmosphere and Surface - Cycle 3', 3,
     'John T. Clarke, "FUV Spectroscopy of Ios SO2 Atmosphere and Surface - Cycle 3", '
     'HST Program 4600, 1993.'),
    (2957, 'High Resolution UV Spectroscopy of Triton', 1,
     'S. Alan Stern, "High Resolution UV Spectroscopy of Triton", '
     'HST Cycle 1 Program 2957, 1992.'),
])
def test_citation_from_observations(tmp_path, propno, title, cycle, description):
    info = Citation_Information.create_from_file(_write(tmp_path, _summary(propno)))
    assert info.propno == propno
    assert info.category == SUMMARIES[propno][0]
    assert info.cycle == cycle
    assert info.title == title
    assert info.description == description


@pytest.mark.parametrize('title,mjd,expected', [
    ('Comet Levy', CYCLE_1_START_MJD - 1, 0),       # observed only before Cycle 1
    ('Jupiter Aurora Cycle 2', CYCLE_1_START_MJD + 500, 2),
    ('Jupiter Aurora Cycle 2', CYCLE_1_START_MJD - 1, 2),   # the title wins
    # A title naming several cycles is ignored
    ('Europa Cycle 3 - High, Carryover to Cycle 4', CYCLE_1_START_MJD - 1, 0),
])
def test_cycle_of_observations(title, mjd, expected):
    assert cycle_of_observations(title, mjd) == expected


def test_cycle_of_observations_unknown():
    with pytest.raises(ValueError, match='cannot tell the cycle'):
        cycle_of_observations('Comet Levy', CYCLE_1_START_MJD)
    with pytest.raises(ValueError, match='cannot tell the cycle'):
        cycle_of_observations('Europa Cycle 3 - High, Carryover to Cycle 4',
                              CYCLE_1_START_MJD + 900)


@pytest.mark.parametrize('field,message', [
    ('proposal_id', 'missing proposal number'),
    ('proposal_pi', 'missing PI'),
    ('obs_title', 'missing title'),
])
def test_citation_from_observations_missing_field(tmp_path, field, message):
    summary = _summary(4548)
    summary[field] = 0 if field == 'proposal_id' else ''
    with pytest.raises(ValueError, match=message):
        citation_information_from_observations(_write(tmp_path, summary))


def test_citation_from_observations_unknown_cycle(tmp_path):
    summary = _summary(3064)
    summary['last_observation_mjd'] = CYCLE_1_START_MJD + 1
    with pytest.raises(ValueError, match='cannot tell the cycle.*mast-observations'):
        citation_information_from_observations(_write(tmp_path, summary))


def test_summarize_observations(tmp_path):
    table = Table({'proposal_id': ['4600'] * 3,
                   'proposal_type': ['GO'] * 3,
                   'proposal_pi': ['Clarke, John T.', 'Clarke, John T.', '--'],
                   'obs_title': [SUMMARIES[4600][2], SUMMARIES[4600][2], 'OTHER'],
                   't_max': [49183.0, 49200.9, 49190.0]})
    summary = summarize_observations(table)
    assert summary == _summary(4600)
    # and it round-trips through the JSON file
    path = _write(tmp_path, summary)
    with open(path) as f:
        assert json.load(f) == summary


def test_summarize_no_observations():
    with pytest.raises(ValueError, match='no observation records'):
        summarize_observations(Table({'proposal_id': [], 't_max': []}))


def test_no_abstract_gives_a_description(tmp_path):
    # The investigation label's description may not be empty
    info = Citation_Information.create_from_file(_write(tmp_path, _summary(4113)))
    assert info.abstract_formatted() == ['No abstract is available for this program.']
