##########################################################################################
# tests/test_unidentified_targets.py
#
# Tests that an observation whose target cannot be identified stops labeling: no label is
# written for its visit, rather than a label naming the target "UNK", which validate
# rejects; and that such a placeholder in a previous label is identified again, not
# copied.
##########################################################################################

import shutil

import pdslogger
import pytest

import hst_pipeline.product_labels as product_labels
from hst_pipeline.product_labels import (label_hst_fits_directories,
                                         previous_target_identifications,
                                         UnidentifiedTargetError)
from hst_pipeline.pipeline import pipeline_label_hst_products

from .utils import golden_filepath, TEST_COPIES_DIR

VISIT = 'hst_07885/visit_01/mastDownload/HST/n4wl01xdq'

JUPITER: tuple[str, list[str], str, list[str], str] = (
    'Jupiter', ['NAIF ID 599'], 'Planet', [], 'urn:nasa:pds:context:target:planet.jupiter')


def _visit_copy(tmp_path):
    """Copy the golden visit's FITS files to tmp_path; return the directory."""
    target = tmp_path / 'visit'
    shutil.copytree(golden_filepath(f'{TEST_COPIES_DIR}/{VISIT}'), target,
                    ignore=shutil.ignore_patterns('*.lblx'))
    return target


def _label_with_targets(target_ids, previous=''):
    """A minimal label holding the given Target_Identifications."""
    parts = []
    for (name, alts, body_type, _, lid) in target_ids:
        alt_xml = ''.join(f'<alternate_designation>{a}</alternate_designation>'
                          for a in alts)
        parts.append(f'<Target_Identification><name>{name}</name>{alt_xml}'
                     f'<type>{body_type}</type><Internal_Reference>'
                     f'<lid_reference>{lid}</lid_reference>'
                     f'<reference_type>data_to_target</reference_type>'
                     f'</Internal_Reference></Target_Identification>')
    return f'<Product_Observational>{previous}{"".join(parts)}</Product_Observational>'


def _fail_identification(spt_header0, filepath, logger=None):
    raise ValueError(f'Target could not be identified for {filepath}; TARGNAME=U102')


def test_unidentified_target_writes_no_label(tmp_path, monkeypatch):
    visit = _visit_copy(tmp_path)
    monkeypatch.setattr(product_labels, 'hst_target_identifications',
                        _fail_identification)

    with pytest.raises(UnidentifiedTargetError) as excinfo:
        label_hst_fits_directories([str(visit)], retrieval_date='2026-01-02')

    assert [path.endswith('n4wl01xdq_spt.fits') for (path, _) in excinfo.value.failures] \
        == [True]
    assert 'TARGNAME=U102' in excinfo.value.failures[0][1]
    assert str(excinfo.value) == ('Target not identified for 1 observation; no labels '
                                  'written: n4wl01xdq_spt.fits')
    assert list(visit.glob('*.lblx')) == []


def test_unidentified_target_fails_the_task(tmp_path, monkeypatch):
    # hst-label-products exits with an error and does not commit the visit's lists. (The
    # task logger is replaced, so that nothing is written to the pipeline's own logs.)
    monkeypatch.setattr(pipeline_label_hst_products, 'setup_logger',
                        lambda args, argv=None: pdslogger.NullLogger())
    monkeypatch.setattr(pipeline_label_hst_products, 'close_task_logger',
                        lambda logger: None)
    monkeypatch.setattr(pipeline_label_hst_products, 'label_hst_visit',
                        lambda *args, **kwargs: (_ for _ in ()).throw(
                            UnidentifiedTargetError([('x_spt.fits', 'no target')])))
    committed = []
    monkeypatch.setattr(pipeline_label_hst_products, 'commit_visit_lists',
                        lambda *args: committed.append(args) or [])
    removed = []
    monkeypatch.setattr(pipeline_label_hst_products, 'remove_a_task',
                        lambda *args: removed.append(args))

    with pytest.raises(UnidentifiedTargetError):
        pipeline_label_hst_products.main(['--proposal-id', '7885', '--vi', '01',
                                          '--old', str(tmp_path / 'none'), '-q'])
    assert committed == []
    assert removed == []


def test_identified_targets_are_written(tmp_path, monkeypatch):
    visit = _visit_copy(tmp_path)
    monkeypatch.setattr(product_labels, 'hst_target_identifications',
                        lambda spt_header0, filepath, logger=None: [JUPITER])

    label_hst_fits_directories([str(visit)], retrieval_date='2026-01-02')

    raw_label = (visit / 'n4wl01xdq_raw.lblx').read_text()
    assert '<name>Jupiter</name>' in raw_label
    assert 'UNK' not in raw_label.partition('<Target_Identification>')[2] \
                                 .partition('</Target_Identification>')[0]


@pytest.mark.parametrize('xml_content', ['', None])
def test_previous_target_identifications_none(xml_content):
    assert previous_target_identifications(xml_content) == []


def test_previous_target_identifications_kept():
    xml_content = _label_with_targets([JUPITER])
    assert previous_target_identifications(xml_content) == [JUPITER]


@pytest.mark.parametrize('placeholder', [
    ('UNK', [], 'UNK', [], 'UNK'),
    ('UNK', [], 'UNK', [], 'urn:nasa:pds:context:target:UNK'),
    ('U102', [], 'Star', [], 'urn:nasa:pds:context:target:'),
])
def test_previous_target_identifications_placeholder(placeholder):
    # A previous label with any unidentified target is identified again, all of it
    xml_content = _label_with_targets([JUPITER, placeholder])
    assert previous_target_identifications(xml_content) == []


# A Kuiper belt object observed with the HRC, and an ACS/WFC exposure taken in parallel
# with it (TARGNAME "ANY"), which shares its TARG_ID and orbit (program 10514)
KBO_HEADER = {'TARG_ID': '10514_3', 'TARGNAME': '79360',
              'MT_LV1_1': 'TYPE=ASTEROID,A=43.906627137,E=0.01367083,I=2.2464086,'
                          'O=304.3695'}
PARALLEL_HEADER = dict(KBO_HEADER, TARGNAME='ANY')
SILA: tuple[str, list[str], str, list[str], str] = (
    '79360 Sila-Nunam', [], 'Trans-Neptunian Object', [],
    'urn:nasa:pds:context:target:trans-neptunian_object.79360_sila-nunam')


@pytest.mark.parametrize('header,expected', [
    (PARALLEL_HEADER, True),
    (dict(PARALLEL_HEADER, TARGNAME=' any '), True),
    (KBO_HEADER, False),
    ({}, False),
])
def test_is_parallel_target(header, expected):
    assert product_labels.is_parallel_target(header) is expected


def test_target_key():
    assert product_labels.target_key(PARALLEL_HEADER) == product_labels.target_key(
        KBO_HEADER)
    assert product_labels.target_key(dict(KBO_HEADER, TARG_ID='10514_4')) != \
        product_labels.target_key(KBO_HEADER)
    assert product_labels.target_key(dict(KBO_HEADER, MT_LV1_1='STD=JUPITER')) != \
        product_labels.target_key(KBO_HEADER)


def test_parallel_target_identifications():
    key = product_labels.target_key(KBO_HEADER)
    other = product_labels.target_key(dict(KBO_HEADER, TARG_ID='10514_4'))
    any_key = product_labels.target_key(dict(KBO_HEADER, TARG_ID='ANY'))
    failed = {'j9fw03020': ('j9fw03020_spt.fits', key),
              'j9fw04020': ('j9fw04020_spt.fits', other),       # no matching exposure
              'jbu511okq': ('jbu511okq_spt.fits', any_key)}     # TARG_ID names no target
    identified = {key: [SILA], any_key: [JUPITER]}
    resolved = product_labels.parallel_target_identifications(failed, identified,
                                                              pdslogger.NullLogger())
    assert resolved == {'j9fw03020': [SILA]}


@pytest.mark.parametrize('header,expected', [
    ({'TARGNAME': 'WAVE', 'TARG_ID': ''}, True),
    ({'TARGNAME': ' wave '}, True),
    (KBO_HEADER, False),
    (PARALLEL_HEADER, False),
    ({}, False),
])
def test_is_calibration_target(header, expected):
    assert product_labels.is_calibration_target(header) is expected


def test_calibration_target_identifications():
    # 17780's lfee01fgq, a COS wavelength calibration between exposures of 3I/ATLAS
    key = product_labels.target_key(KBO_HEADER)
    other = product_labels.target_key(dict(KBO_HEADER, TARG_ID='10514_4'))
    failed = {'lfee01fgq': 'lfee01fgq_spt.fits', 'lfee01fsq': 'lfee01fsq_spt.fits'}
    logger = pdslogger.NullLogger()

    # The visit's exposures share their targets, even under different keys
    resolved = product_labels.calibration_target_identifications(
        failed, {key: [SILA], other: [SILA]}, logger)
    assert resolved == {'lfee01fgq': [SILA], 'lfee01fsq': [SILA]}

    # They differ, or there are none
    assert product_labels.calibration_target_identifications(
        failed, {key: [SILA], other: [JUPITER]}, logger) == {}
    assert product_labels.calibration_target_identifications(failed, {}, logger) == {}


def test_calibration_target_takes_identified_targets(tmp_path, monkeypatch):
    # As in test_parallel_target_takes_identified_targets, for a calibration exposure
    visit = _visit_copy(tmp_path)
    monkeypatch.setattr(product_labels, 'is_calibration_target', lambda header: True)
    monkeypatch.setattr(product_labels, 'calibration_target_identifications',
                        lambda failed, identified, logger=None:
                        {ipppssoot: [JUPITER] for ipppssoot in failed})
    monkeypatch.setattr(product_labels, 'hst_target_identifications',
                        _fail_identification)

    label_hst_fits_directories([str(visit)], retrieval_date='2026-01-02')

    raw_label = (visit / 'n4wl01xdq_raw.lblx').read_text()
    assert '<name>Jupiter</name>' in raw_label


def test_parallel_target_takes_identified_targets(tmp_path, monkeypatch):
    # The golden visit's one exposure stands in for both: the first identification fails
    # as for a parallel exposure, and resolves from the targets recorded for the same key
    visit = _visit_copy(tmp_path)
    monkeypatch.setattr(product_labels, 'is_parallel_target', lambda header: True)
    monkeypatch.setattr(product_labels, 'parallel_target_identifications',
                        lambda failed, identified, logger=None:
                        {ipppssoot: [JUPITER] for ipppssoot in failed})
    monkeypatch.setattr(product_labels, 'hst_target_identifications',
                        _fail_identification)

    label_hst_fits_directories([str(visit)], retrieval_date='2026-01-02')

    raw_label = (visit / 'n4wl01xdq_raw.lblx').read_text()
    assert '<name>Jupiter</name>' in raw_label
