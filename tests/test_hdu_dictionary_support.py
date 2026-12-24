##########################################################################################
# tests/test_hdu_dictionary_support.py
#
# Tests for the data classes and axes that hdu_dictionary_support assigns to FITS data
# objects.
##########################################################################################

import numpy as np
import pdslogger
import pytest
from astropy.io import fits

from hst_pipeline.product_labels.hdu_data_descriptions import DATA_CLASS_TO_NOUN
from hst_pipeline.product_labels.hdu_dictionary_support import (
    fill_hdu_dictionary,
    repair_hdu_dictionaries,
    SCIENCE_ARRAY_CLASS_SUFFIX,
    UNIT_TRANSLATOR,
    science_array_class_suffix,
)


@pytest.mark.parametrize('instrument_id,obstype,expected', [
    ('COS',  'IMAGING',       '_Image'),
    ('COS',  'SPECTROSCOPIC', '_Spectrum'),
    ('COS',  None,            '_Spectrum'),
    ('STIS', 'IMAGING',       '_Image'),
    ('STIS', 'SPECTROSCOPIC', '_Spectrum'),
    ('FOS',  'IMAGING',       '_Spectrum'),
    ('ACS',  'SPECTROSCOPIC', '_Image'),
    ('FGS',  None,            ''),
])
def test_science_array_class_suffix(instrument_id, obstype, expected):
    header = fits.Header()
    if obstype:
        header['OBSTYPE'] = obstype
    assert science_array_class_suffix(instrument_id, header) == expected


@pytest.mark.parametrize('fgwa_id,expected', [
    ('CAM', '_Image'),      # camera mirror, e.g., target acquisitions
    ('H27', '_Spectrum'),   # grating
    ('PRI', '_Spectrum'),   # prism
])
def test_science_array_class_suffix_fos_mirror(fgwa_id, expected):
    header = fits.Header()
    header['FGWA_ID'] = fgwa_id
    assert science_array_class_suffix('FOS', header) == expected
    # FGWA_ID means nothing to other instruments
    assert science_array_class_suffix('GHRS', header) == '_Spectrum'


def test_science_array_class_suffix_without_header():
    assert science_array_class_suffix('COS') == '_Spectrum'
    assert science_array_class_suffix('WFPC2') == '_Image'


def _cos_file(tmp_path, obstype):
    """Write a COS file shaped like a NUV flt file: an empty primary HDU, then SCI and DQ
    arrays. Return its path and its open HDUList."""
    primary = fits.PrimaryHDU()
    primary.header['INSTRUME'] = 'COS'
    primary.header['OBSTYPE'] = obstype
    sci = fits.ImageHDU(np.zeros((8, 8), dtype='float32'), name='SCI')
    dq = fits.ImageHDU(np.zeros((8, 8), dtype='int16'), name='DQ')
    path = tmp_path / f'lbg501e8q_flt_{obstype.lower()}.fits'
    fits.HDUList([primary, sci, dq]).writeto(path)
    return (str(path), fits.open(path))


@pytest.mark.parametrize('obstype,expected', [
    ('IMAGING',       'Array_2D_Image'),
    ('SPECTROSCOPIC', 'Array_2D_Spectrum'),
])
def test_fill_hdu_dictionary_cos_arrays(tmp_path, obstype, expected):
    # The arrays of a COS NUV image, e.g., a target acquisition, are images; otherwise
    # they are spectra. The class comes from the primary header, not the extension's.
    (path, hdulist) = _cos_file(tmp_path, obstype)
    with hdulist:
        classes = [fill_hdu_dictionary(hdu, k, 'COS', path,
                                       primary_header=hdulist[0].header)
                   ['data']['data_class'] for (k, hdu) in enumerate(hdulist)]
    assert classes == ['', expected, expected]


def _fos_raw_file(tmp_path, shape, fgwa_id):
    """Write an FOS raw (d0f) file shaped like a waivered GEIS file: the readouts (GEIS
    groups) in a primary array of the given shape, followed by the table of group
    parameters. Return its path and its open HDUList."""
    primary = fits.PrimaryHDU(np.zeros(shape, dtype='float32'))
    primary.header['INSTRUME'] = 'FOS'
    primary.header['FGWA_ID'] = fgwa_id
    primary.header['BUNIT'] = 'COUNTS'
    groups = fits.TableHDU.from_columns([fits.Column(name='FILLCNT', format='I11',
                                                     array=np.zeros(shape[0]))],
                                        name='y3hka102t_cvt.d0h.tab')
    path = tmp_path / f'y3hka102t_d0f_{fgwa_id.lower()}_{len(shape)}d.fits'
    fits.HDUList([primary, groups]).writeto(path)
    return (str(path), fits.open(path))


@pytest.mark.parametrize('shape,fgwa_id,data_class,axis_names,elements', [
    # 06755 visit a1: three readouts of dispersed-light IMAGE mode, at three Y-steps
    ((3, 3, 2064), 'H27', 'Array_3D_Spectrum', ['Readout', 'Y-Step', 'Pixel'],
     [3, 3, 2064]),
    # 01290 visit 03: two readouts of a camera-mirror target acquisition image
    ((2, 16, 96), 'CAM', 'Array_3D_Image', ['Readout', 'Y-Step', 'Pixel'],
     [2, 16, 96]),
    # Several readouts with one Y-step each: the unit middle axis is dropped
    ((4, 1, 2064), 'H19', 'Array_2D_Spectrum', ['Line', 'Sample'], [4, 2064]),
    # A single camera-mirror image
    ((64, 96), 'CAM', 'Array_2D_Image', ['Line', 'Sample'], [64, 96]),
    # A single readout of a single spectrum
    ((1, 2064), 'H27', 'Array_1D_Spectrum', ['Sample'], [2064]),
])
def test_fill_hdu_dictionary_fos_raw_arrays(tmp_path, shape, fgwa_id, data_class,
                                            axis_names, elements):
    (path, hdulist) = _fos_raw_file(tmp_path, shape, fgwa_id)
    with hdulist:
        data = fill_hdu_dictionary(hdulist[0], 0, 'FOS', path)['data']
    assert data['data_class'] == data_class
    assert data['axis_names'] == axis_names
    assert data['elements'] == elements
    assert data['axes'] == len(elements)
    assert data['sequence_numbers'] == list(range(1, len(elements) + 1))


def test_fill_hdu_dictionary_stis_peakup(tmp_path):
    # o57ha3lhq_raw.fits (07316): a 3-step linear peak-up after the SCI, ERR, and DQ
    # extensions of its confirmation image
    path = tmp_path / 'o57ha3lhq_raw.fits'
    peakup = fits.ImageHDU(np.array([[153, 11048, 0]], dtype='int32'), name='PEAKUP')
    peakup.header['BUNIT'] = 'COUNTS'
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(np.zeros((32, 32), dtype='int16'), name='SCI'),
                  peakup]).writeto(path)
    with fits.open(path) as hdulist:
        data = fill_hdu_dictionary(hdulist[2], 2, 'STIS', str(path),
                                   primary_header=hdulist[0].header)['data']
    assert data['data_class'] == 'Array_1D'
    assert data['axis_names'] == ['Scan Step']
    assert data['elements'] == [3]


def test_fill_hdu_dictionary_wfpc2_detectors(tmp_path):
    # A WFPC2 c0m-like primary array stacks the four detectors
    path = tmp_path / 'u2xx0101t_c0m.fits'
    fits.HDUList([fits.PrimaryHDU(np.zeros((4, 8, 8), dtype='float32'))]).writeto(path)
    with fits.open(path) as hdulist:
        data = fill_hdu_dictionary(hdulist[0], 0, 'WFPC2', str(path))['data']
    assert data['data_class'] == 'Array_3D_Image'
    assert data['axis_names'] == ['Detector', 'Line', 'Sample']
    assert data['elements'] == [4, 8, 8]


@pytest.mark.parametrize('instrument_id', sorted(SCIENCE_ARRAY_CLASS_SUFFIX))
@pytest.mark.parametrize('shape', [(8,), (8, 8), (2, 8, 8)])
@pytest.mark.parametrize('extname', ['SCI', 'OTHER'])
@pytest.mark.parametrize('header_values', [{}, {'OBSTYPE': 'IMAGING'},
                                           {'FGWA_ID': 'CAM'}])
def test_every_array_class_has_a_noun(tmp_path, instrument_id, shape, extname,
                                      header_values):
    # Every array class that labeling assigns must be describable;
    # fill_hdu_data_descriptions looks it up in DATA_CLASS_TO_NOUN. As in labeling, the
    # HDU dictionaries are repaired first, which renames classes PDS4 lacks, such as
    # Array_1D_Image.
    path = tmp_path / 'x0xx0101t_raw.fits'
    primary = fits.PrimaryHDU()
    primary.header.update(header_values)
    array = fits.ImageHDU(np.zeros(shape, dtype='float32'), name=extname)
    fits.HDUList([primary, array]).writeto(path)
    with fits.open(path) as hdulist:
        hdu_dicts = [fill_hdu_dictionary(hdu, k, instrument_id, str(path),
                                         primary_header=hdulist[0].header)
                     for (k, hdu) in enumerate(hdulist)]
    repair_hdu_dictionaries(hdu_dicts, str(path), pdslogger.NullLogger())
    for hdu_dict in hdu_dicts:
        assert hdu_dict['data']['data_class'] in DATA_CLASS_TO_NOUN


def test_fill_hdu_dictionary_reads_obstype_from_primary_hdu(tmp_path):
    # Without a primary header, a data array in the primary HDU is classified by its own
    # header.
    path = tmp_path / 'o4xx01aaq_raw.fits'
    primary = fits.PrimaryHDU(np.zeros((8, 8), dtype='float32'))
    primary.header['OBSTYPE'] = 'IMAGING'
    fits.HDUList([primary]).writeto(path)
    with fits.open(path) as hdulist:
        hdu_dict = fill_hdu_dictionary(hdulist[0], 0, 'STIS', str(path))
    assert hdu_dict['data']['data_class'] == 'Array_2D_Image'


@pytest.mark.parametrize('unit, expected', [('Counts', 'count'), ('K', 'K')])
def test_unit_translator(unit, expected):
    # Units of WFPC/WFPC2 SI_Specific columns and NICMOS epc values
    assert UNIT_TRANSLATOR[unit] == expected


def _epc_table(path, unit):
    """Write a NICMOS-epc-like file whose one table has a VALUE column in the given unit;
    return the logger's warning count and the column's unit in the label."""
    table = fits.BinTableHDU.from_columns([
        fits.Column(name='TIME', format='D', unit='MJD', array=[54309.18]),
        fits.Column(name='VALUE', format='D', unit=unit, array=[1207.6]),
    ], name='MNCORSPD')
    path.parent.mkdir()
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    logger = pdslogger.PdsLogger(f'test.epc-units-{path.parent.name}-{path.stem}')
    logger.open('test')
    with fits.open(path) as hdulist:
        hdu_dict = fill_hdu_dictionary(hdulist[1], 1, 'NICMOS', str(path), logger)
    return (logger.close()[2], hdu_dict['data']['units'][1])


@pytest.mark.parametrize('unit, expected', [('rps', 'Hz'), ('A', 'A')])
def test_epc_units(tmp_path, unit, expected):
    # n9z702d2j_epc.fits (11118): cooling-system rotation speeds and a current
    assert _epc_table(tmp_path / unit / 'n9z702d2j_epc.fits', unit) == (0, expected)


def test_ampere_is_recognized_only_in_epc_files(tmp_path):
    # Elsewhere, "A" may mean Angstroms, so it still warns
    assert _epc_table(tmp_path / 'spt' / 'n9z702d2q_spt.fits', 'A') == (1, 'A')


def test_lowercase_tform(tmp_path):
    # The GTI table of 17470's ofap20010_tag gives TFORM1 = 'd'; FITS requires uppercase
    table = fits.BinTableHDU.from_columns([
        fits.Column(name='START', format='D', array=[1.0]),
        fits.Column(name='STOP', format='D', array=[2.0]),
    ], name='GTI')
    path = tmp_path / 'ofap20010_tag.fits'
    fits.HDUList([fits.PrimaryHDU(), table]).writeto(path)
    content = path.read_bytes()
    for k in (1, 2):
        content = content.replace(f"TFORM{k}  = 'D       '".encode(),
                                  f"TFORM{k}  = 'd       '".encode())
    path.write_bytes(content)
    with fits.open(path) as hdulist:
        assert hdulist[1].header['TFORM1'] == 'd'
        hdu_dict = fill_hdu_dictionary(hdulist[1], 1, 'STIS', str(path),
                                       pdslogger.NullLogger())
    assert hdu_dict['data']['data_types'] == ['IEEE754MSBDouble'] * 2
    assert hdu_dict['data']['field_lengths'] == [8, 8]
