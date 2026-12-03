##########################################################################################
# tests/test_hdu_data_descriptions.py
#
# Tests for the descriptions that hdu_data_descriptions gives FITS data objects by EXTNAME.
##########################################################################################

import pytest

from hst_pipeline.product_labels import suffix_info
from hst_pipeline.product_labels.hdu_data_descriptions import (DESCRIPTIONS,
                                                               EXTRA_DESCRIPTIONS)

# Suffixes of waivered files whose name does not lead to a group-parameter table:
#   jif     a jitter file; its tables are described by SUFFIX_INFO.
#   cbf, cgf, cuf
#           FOC files whose structure has not been seen in staged data yet.
#   d1f, q1f
#           GHRS files holding only a primary array (unlike the FOS files of these
#           suffixes, which are followed by a table).
NO_GROUP_TABLE = {
    'FOC' : {'jif', 'cbf', 'cgf', 'cuf'},
    'FOS' : {'jif'},
    'GHRS': {'jif', 'd1f', 'q1f'},
}


def _group_table_extnames(instrument_id):
    """The EXTNAME of the table of GEIS group parameters that follows the primary array
    in each waivered file of this instrument: "D0H" for "_d0f", "Q1H" for "_q1f", etc."""
    suffixes = suffix_info.ALL_SUFFIXES[instrument_id]
    return sorted(suffix[:2].upper() + 'H' for suffix in suffixes
                  if len(suffix) == 3 and suffix.endswith('f')
                  and suffix not in NO_GROUP_TABLE.get(instrument_id, set()))


@pytest.mark.parametrize('instrument_id', sorted(suffix_info.WAIVERED_INSTRUMENTS))
def test_every_group_table_is_described(instrument_id):
    # An undescribed EXTNAME is logged as an error and leaves the label's description
    # of that table empty.
    extra = EXTRA_DESCRIPTIONS.get(instrument_id, {})
    missing = [extname for extname in _group_table_extnames(instrument_id)
               if extname not in DESCRIPTIONS and extname not in extra]
    assert missing == []


@pytest.mark.parametrize('extname,words', [
    ('D1H', 'trailer line in HDU[0]'),
    ('Q1H', 'trailer line data quality mask in HDU[0]'),
])
def test_fos_trailer_line_tables(extname, words):
    # The tables of group parameters in FOS "_d1f" and "_q1f" files, e.g.,
    # y0z70302t_d1f.fits (01290)
    assert words in EXTRA_DESCRIPTIONS['FOS'][extname]


def test_stis_peakup():
    # The PEAKUP extension of a STIS ACQ/PEAK raw file, e.g., o57ha3lhq_raw.fits (07316),
    # refers to the confirmation image in HDU[1]
    text = DESCRIPTIONS['PEAKUP'].format(name='SCI', noun='image', hdu=1)
    assert 'peak-up scan' in text
    assert 'SCI image, HDU[1]' in text
