##########################################################################################
# tests/test_hst_dictionary_support.py
#
# Tests for fill_hst_dictionary, using small synthetic FITS headers, for the plate scale
# nilReason, for the exposure time of HSP star-sky observations, and for the detectors of
# COS/FUV spectra.
##########################################################################################

from astropy.io import fits
import numpy as np
import pytest

from hst_pipeline.product_labels.get_time_coordinates import (get_time_coordinates,
                                                              hsp_exposure_time)
from hst_pipeline.product_labels.hst_dictionary_support import fill_hst_dictionary
from hst_pipeline.product_labels.suffix_info import plate_scale_nil_reason


def _hdulist(**keywords):
    """Return an HDUList whose primary header holds the given keywords."""
    hdu = fits.PrimaryHDU()
    for (key, value) in keywords.items():
        hdu.header[key] = value
    return fits.HDUList([hdu])


@pytest.mark.parametrize('ref_keywords,spt_keywords,expected', [
    # Science file: OPT_ELEM wins
    ({'OPT_ELEM': 'G130M', 'DETECTOR': 'FUV'}, {'SPEC_1': 'G140L'}, 'G130M'),
    # NUV imaging: the mirror is the optical element
    ({'OPT_ELEM': 'MIRRORA', 'DETECTOR': 'NUV'}, {'SPEC_1': 'MIRRORA'}, 'MIRRORA'),
    # Ancillary file without OPT_ELEM (jit, trl, asn...): use the spt file's SPEC_1
    ({}, {'SPEC_1': 'G140L'}, 'G140L'),
    # Neither available
    ({}, {}, 'UNK'),
])
def test_cos_filter_name(ref_keywords, spt_keywords, expected):
    ref = _hdulist(INSTRUME='COS', **ref_keywords)
    spt = _hdulist(INSTRUME='COS', **spt_keywords)
    hst_dictionary = fill_hst_dictionary(ref, spt, '/tmp/ld8x01doq_x1d.fits')
    assert hst_dictionary['filter_name'] == expected


@pytest.mark.parametrize('instrument_id,expected', [
    ('COS', 'inapplicable'),
    ('FGS', 'inapplicable'),
    ('FOS', 'inapplicable'),
    ('GHRS', 'inapplicable'),
    ('HSP', 'inapplicable'),
    ('ACS', 'missing'),
    ('STIS', 'missing'),
    ('WFPC2', 'missing'),
])
def test_plate_scale_nil_reason(instrument_id, expected):
    assert plate_scale_nil_reason(instrument_id) == expected


# v1le0103t (program 03373): 45312 samples of 0.01 s, but EXPTIME 906.24 s
HSP_KEYWORDS = {'INSTRUME': 'HSP', 'APER_1': '1.0', 'SPEC_1': 'F750W',
                'CONFIG': 'HSP/VIS/PMT', 'SAMPTIME': 0.009999999776483,
                'EXPTIME': 906.2399902344, 'EXPSTART': 49272.26624484,
                'EXPEND': 49272.27674092, 'DATE-OBS': '12/10/93', 'TIME-OBS': '06:23:23'}


def _hsp_hdulist(shape, **keywords):
    """Return an HDUList of an HSP file with a data array of the given shape."""
    hdulist = fits.HDUList([fits.PrimaryHDU(np.zeros(shape, dtype='float32'))])
    hdulist[0].header.update({**HSP_KEYWORDS, **keywords})
    return hdulist


@pytest.mark.parametrize('shape,keywords,expected', [
    # A star-sky time series: EXPTIME is twice the samples times SAMPTIME
    ((45312,), {}, 453.12),
    # An area scan: EXPTIME is right
    ((20, 20), {'SAMPTIME': 0.1, 'EXPTIME': 40.}, None),
    # A time series whose EXPTIME is the samples times SAMPTIME
    ((400,), {'SAMPTIME': 0.1, 'EXPTIME': 40.}, None),
    # No SAMPTIME, or another instrument
    ((45312,), {'SAMPTIME': 0.}, None),
    ((45312,), {'INSTRUME': 'FOS'}, None),
])
def test_hsp_exposure_time(shape, keywords, expected):
    duration = hsp_exposure_time(_hsp_hdulist(shape, **keywords)[0].header)
    if expected is None:
        assert duration is None
    else:
        assert duration == pytest.approx(expected)


def test_hsp_exposure_duration_and_stop_time_are_halved():
    hdulist = _hsp_hdulist((45312,))
    hst_dictionary = fill_hst_dictionary(hdulist, hdulist, '/tmp/v1le0103t_d0f.fits')
    assert hst_dictionary['exposure_duration'] == 453.12

    (start, stop, is_actual) = get_time_coordinates(hdulist, hdulist,
                                                    '/tmp/v1le0103t_d0f.fits')
    assert (start, stop, is_actual) == ('1993-10-12T06:23:23Z',
                                        '1993-10-12T06:30:57Z', True)


def test_hsp_area_scan_exposure_is_unchanged():
    hdulist = _hsp_hdulist((20, 20), SAMPTIME=0.1, EXPTIME=40.,
                           EXPEND=49272.26624484 + 40. / 86400.)
    hst_dictionary = fill_hst_dictionary(hdulist, hdulist, '/tmp/v1630101t_d0f.fits')
    assert hst_dictionary['exposure_duration'] == 40.

    (_, stop, _) = get_time_coordinates(hdulist, hdulist, '/tmp/v1630101t_d0f.fits')
    assert stop == '1993-10-12T06:24:03Z'


def _cos_fuv_hdulist(segments, header_segment):
    """Return an HDUList of a COS/FUV spectrum whose table has one row per segment."""
    primary = fits.PrimaryHDU()
    primary.header.update({'INSTRUME': 'COS', 'DETECTOR': 'FUV', 'OPT_ELEM': 'G130M',
                           'SEGMENT': header_segment})
    column = fits.Column(name='SEGMENT', format='4A', array=np.array(segments, dtype='U4'))
    return fits.HDUList([primary, fits.BinTableHDU.from_columns([column])])


@pytest.mark.parametrize('segments,header_segment,expected', [
    # The table's rows name the segments
    (['FUVB', 'FUVA'], 'BOTH', ['FUVA', 'FUVB']),
    (['FUVA'], 'FUVA', ['FUVA']),
    # An exposure that recorded nothing (15848's le2o03010): no rows, so use the header
    ([], 'FUVA', ['FUVA']),
    ([], 'BOTH', ['FUVA', 'FUVB']),
])
def test_cos_fuv_detector_ids(tmp_path, segments, header_segment, expected):
    filepath = str(tmp_path / 'le2o03010_x1dsum.fits')
    hdulist = _cos_fuv_hdulist(segments, header_segment)
    hdulist.writeto(filepath)
    hst_dictionary = fill_hst_dictionary(hdulist, hdulist, filepath)
    assert hst_dictionary['detector_ids'] == expected
    assert hst_dictionary['targeted_detector_ids'] == expected
