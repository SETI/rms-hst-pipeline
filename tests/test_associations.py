##########################################################################################
# tests/test_associations.py
#
# Tests for reading ASN tables, for the prior suffixes that link each product to the
# files it was made from, for the combined products that give an association's
# metadata, for the chips of its ACS/WFC images and the segments of a COS/FUV spectrum
# that names none, which come from its exposures, and for the associated files and the
# exposures that a STIS association can lack.
##########################################################################################

from astropy.io import fits
import numpy as np

from hst_pipeline.product_labels import association_observation_id
from hst_pipeline.product_labels import fill_hst_dictionary
from hst_pipeline.product_labels import needs_source_detector_ids
from hst_pipeline.product_labels import association_product_dicts
from hst_pipeline.product_labels import read_associations
from hst_pipeline.product_labels import remove_empty_ipppssoots
from hst_pipeline.product_labels import stored_exposures
from hst_pipeline.product_labels import use_source_detector_ids
from hst_pipeline.product_labels import suffix_info
from hst_pipeline.product_labels.hdu_data_descriptions import \
    associated_suffix_is_optional


def _asn(rows):
    names = [name for (name, _) in rows]
    types = [memtype for (_, memtype) in rows]
    hdu = fits.BinTableHDU.from_columns([
        fits.Column(name='MEMNAME', format='14A', array=names),
        fits.Column(name='MEMTYPE', format='14A', array=types),
        fits.Column(name='MEMPRSNT', format='L', array=[True] * len(rows)),
    ])
    return fits.HDUList([fits.PrimaryHDU(), hdu])


def test_dither_product_gets_every_exposure():
    # j9mm03010_asn.fits: a dithered CR-SPLIT association
    hdulist = _asn([('J9MM03NWQ', 'EXP-CR1'), ('J9MM03NXQ', 'EXP-CR1'),
                    ('J9MM03O2Q', 'EXP-CR2'), ('J9MM03O3Q', 'EXP-CR2'),
                    ('J9MM03010', 'PROD-DTH'), ('J9MM03011', 'PROD-CR1'),
                    ('J9MM03012', 'PROD-CR2')])
    assert read_associations(hdulist, 'j9mm03010_asn.fits') == {
        'j9mm03010': [('j9mm03nwq', 'EXP'), ('j9mm03nxq', 'EXP'),
                      ('j9mm03o2q', 'EXP'), ('j9mm03o3q', 'EXP')],
        'j9mm03011': [('j9mm03nwq', 'EXP'), ('j9mm03nxq', 'EXP')],
        'j9mm03012': [('j9mm03o2q', 'EXP'), ('j9mm03o3q', 'EXP')],
    }


def test_dither_product_with_its_own_exposures():
    hdulist = _asn([('IB1A01A1Q', 'EXP-DTH'), ('IB1A01A2Q', 'EXP-DTH'),
                    ('IB1A01010', 'PROD-DTH')])
    assert read_associations(hdulist, 'ib1a01010_asn.fits') == {
        'ib1a01010': [('ib1a01a1q', 'EXP-DTH'), ('ib1a01a2q', 'EXP-DTH')],
    }


def test_prior_suffixes_cannot_be_altered():
    # The labeler once intersected this set in place, emptying it for every later
    # IPPPSSOOT of the visit, so a later drz lost its references to its flt files.
    prior = suffix_info.get_prior_suffixes('drz', 'ACS')
    assert prior == {'flt'}
    prior &= set()
    assert suffix_info.get_prior_suffixes('drz', 'ACS') == {'flt'}


def _ipppssoot_dict(suffixes, associates):
    ipppssoot_dict = {suffix: {'suffix': suffix} for suffix in suffixes}
    ipppssoot_dict['all_suffixes'] = set(suffixes)
    ipppssoot_dict['associates'] = associates
    return ipppssoot_dict


def test_association_products():
    # j9mm03051: its drz, not its exposures' raw files, gives its metadata
    exposures = [('j9mm03obq', 'EXP-CRJ'), ('j9mm03ocq', 'EXP-CRJ')]
    ipppssoot_dict = _ipppssoot_dict(['asn', 'drz', 'drc', 'jif', 'jit', 'spt', 'trl'],
                                     exposures)
    assert [d['suffix'] for d in association_product_dicts(ipppssoot_dict)] == ['drz']

    # A STIS association has its own raw file
    ipppssoot_dict = _ipppssoot_dict(['asn', 'raw', 'crj', 'sx2', 'spt', 'trl'],
                                     exposures)
    assert [d['suffix'] for d in association_product_dicts(ipppssoot_dict)] == ['raw']


def test_no_association_products():
    # j9mm03011, a CR-SPLIT product with no file of its own beyond ancillary ones
    exposures = [('j9mm03nwq', 'EXP'), ('j9mm03nxq', 'EXP')]
    assert association_product_dicts(_ipppssoot_dict(['jif', 'jit', 'spt', 'trl'],
                                                     exposures)) == []
    # An exposure, which has no associates
    assert association_product_dicts(_ipppssoot_dict(['raw', 'flt', 'spt'], [])) == []


def test_association_observation_id():
    exposures = [('lbg501eaq', 'EXP-FP'), ('lbg501ecq', 'EXP-FP')]
    # COS x1dsum: ROOTNAME names an exposure, ASN_ID the association
    assert association_observation_id('lbg501eaq', 'LBG501010', exposures) == 'lbg501010'
    # ACS drz: ROOTNAME names the product
    assert association_observation_id('j9mm03051', '', exposures) == 'j9mm03051'
    assert association_observation_id('j9mm03010', 'J9MM03010', exposures) == 'j9mm03010'


def _wfc_file(path, ccdchips, aperture='WFC2-2K'):
    primary = fits.PrimaryHDU()
    for (key, value) in [('INSTRUME', 'ACS'), ('DETECTOR', 'WFC'), ('APERTURE', aperture),
                         ('PROPOSID', 10782)]:
        primary.header[key] = value
    hdus = [primary]
    for (k, ccdchip) in enumerate(ccdchips):
        hdu = fits.ImageHDU(name='SCI', ver=k+1)
        hdu.header['CCDCHIP'] = ccdchip
        hdus.append(hdu)
    fits.HDUList(hdus).writeto(path)
    return str(path)


def test_use_source_detector_ids(tmp_path):
    # j9mm03051: its drz has CCDCHIP = -999, which would mean both chips; its exposures
    # are on WFC2 only
    drz = _wfc_file(tmp_path / 'j9mm03051_drz.fits', [-999])
    raws = [_wfc_file(tmp_path / f'j9mm03{x}_raw.fits', [2]) for x in ('obq', 'ocq')]
    with fits.open(drz) as spt:
        hst_dictionary = fill_hst_dictionary(spt, spt, drz)
        assert hst_dictionary['detector_ids'] == ['WFC1', 'WFC2']
        assert hst_dictionary['detector_id_vs_extver'] == {1: ''}

        use_source_detector_ids(hst_dictionary, raws, spt)
        assert hst_dictionary['detector_ids'] == ['WFC2']
        assert hst_dictionary['detector_id_vs_extver'] == {}

        # A full-frame exposure covers both chips
        full = _wfc_file(tmp_path / 'j9mm03oeq_raw.fits', [2, 1], aperture='WFC')
        hst_dictionary = fill_hst_dictionary(spt, spt, drz)
        use_source_detector_ids(hst_dictionary, [full], spt)
        assert hst_dictionary['detector_ids'] == ['WFC1', 'WFC2']


def _cos_fuv_file(path, segment=None, table_segments=None):
    """Write a COS/FUV file: a rawtag with no table, or a spectrum whose table has one
    row per segment in table_segments. segment, if given, is the header's SEGMENT."""
    primary = fits.PrimaryHDU()
    primary.header.update({'INSTRUME': 'COS', 'DETECTOR': 'FUV', 'OPT_ELEM': 'G130M'})
    if segment:
        primary.header['SEGMENT'] = segment
    hdus = [primary]
    if table_segments is not None:
        column = fits.Column(name='SEGMENT', format='4A',
                             array=np.array(table_segments, dtype='U4'))
        hdus.append(fits.BinTableHDU.from_columns([column]))
    else:
        hdus.append(fits.ImageHDU())
    fits.HDUList(hdus).writeto(path)
    return str(path)


def test_cos_fuv_spectrum_naming_no_segment_takes_its_exposures(tmp_path):
    # ledm06010 (16211): its exposures recorded nothing, so its x1dsum's table has no
    # rows, and its header has no SEGMENT
    x1dsum = _cos_fuv_file(tmp_path / 'ledm06010_x1dsum.fits', table_segments=[])
    rawtag_a = _cos_fuv_file(tmp_path / 'ledm06mnq_rawtag_a.fits', segment='FUVA')
    _cos_fuv_file(tmp_path / 'ledm06mnq_rawtag_b.fits', segment='FUVB')
    with fits.open(x1dsum) as hdulist:
        hst_dictionary = fill_hst_dictionary(hdulist, hdulist, x1dsum)
        assert hst_dictionary['detector_ids'] == ['UNK']
        assert needs_source_detector_ids(hst_dictionary)

        use_source_detector_ids(hst_dictionary, [rawtag_a], hdulist)
        assert hst_dictionary['detector_ids'] == ['FUVA', 'FUVB']
        assert hst_dictionary['targeted_detector_ids'] == ['FUVA', 'FUVB']
        assert 'detector_id_vs_extver' not in hst_dictionary


def test_needs_source_detector_ids():
    def needs(instrument_id, channel_id, detector_ids):
        return needs_source_detector_ids({'instrument_id': instrument_id,
                                          'channel_id': channel_id,
                                          'detector_ids': detector_ids})

    assert needs('ACS', 'WFC', ['WFC1', 'WFC2'])
    assert needs('WFC3', 'UVIS', ['UVIS1'])
    assert needs('COS', 'FUV', ['UNK'])
    assert needs('COS', 'FUV', [])
    assert not needs('COS', 'FUV', ['FUVA'])
    assert not needs('COS', 'NUV', ['NUV'])
    assert not needs('ACS', 'HRC', ['HRC'])


def test_stis_association_lacks_x1d_and_x2d():
    # odefa2010 (14903): its _sx1 and _sx2 files have no _x1d or _x2d files
    association = {'associates': [], 'all_suffixes': {'asn', 'raw', 'flt', 'sx1', 'sx2'}}
    assert associated_suffix_is_optional(association, 'sx1', 'STIS')
    assert associated_suffix_is_optional(association, 'sx2', 'STIS')
    assert not associated_suffix_is_optional(association, 'x2d', 'STIS')
    assert not associated_suffix_is_optional(association, 'sx1', 'COS')

    # Not an association: still a warning
    exposure = {'associates': [], 'all_suffixes': {'raw', 'flt', 'sx1'}}
    assert not associated_suffix_is_optional(exposure, 'sx1', 'STIS')


def _files(ipppssoot, expnames_by_suffix):
    ipppssoot_dict = {suffix: {'suffix': suffix, 'expnames': set(expnames)}
                      for (suffix, expnames) in expnames_by_suffix.items()}
    ipppssoot_dict['ipppssoot'] = ipppssoot
    ipppssoot_dict['all_suffixes'] = set(expnames_by_suffix)
    return ipppssoot_dict


def test_stis_exposures_stored_in_association_files():
    # o8m301010 (09296): the science exposure is in its raw and tag files, the wavecals
    # in its wav file; none of them has a file of its own
    association = _files('o8m301010', {'raw': ['o8m301azq'], 'tag': ['o8m301azq'],
                                       'wav': ['o8m301axq', 'o8m301bcq'],
                                       'asn': [], 'trl': []})
    assert stored_exposures(association) == {'o8m301azq', 'o8m301axq', 'o8m301bcq'}

    # Not STIS: an ACS association's missing exposures still warn
    assert stored_exposures(_files('j9mm03010', {'drz': ['j9mm03nwq']})) == set()


def test_remove_empty_ipppssoots():
    # o8m301axq, a wavecal shared by several associations, once got an empty entry
    info_by_ipppssoot = {'o8m301010': {'raw': {}}, 'o8m301axq': {}}
    remove_empty_ipppssoots(info_by_ipppssoot)
    assert list(info_by_ipppssoot) == ['o8m301010']
