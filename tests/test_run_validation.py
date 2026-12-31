##########################################################################################
# tests/test_run_validation.py
#
# Tests for the manifest files that run_validation writes beside the bundle, in
# <HST_BUNDLES>/hst_<nnnnn>-deliverable/, and for the number of validation errors it
# returns.
##########################################################################################

import os
import re
import subprocess
import xml.etree.ElementTree as ET

import pdslogger
import pytest

from hst_pipeline import run_validation
from hst_pipeline.hst_helper import fs_utils


def _write(path, content=b'x'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(content)


def test_manifests_list_paths_relative_to_bundle(tmp_path, monkeypatch):
    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    bundle = tmp_path / 'hst_07885-deliverable' / 'hst_07885'
    _write(bundle / 'bundle.lblx')
    _write(bundle / 'data_nicmos_raw' / 'collection_data_nicmos_raw.lblx')
    _write(bundle / 'data_nicmos_raw' / 'visit_01' / 'n4wl01xdq_raw.lblx')

    run_validation.create_manifest_files(7885, None)

    program_dir = tmp_path / 'hst_07885-deliverable'
    checksums = (program_dir / run_validation.CM_FNAME).read_text().splitlines()
    assert [line.split('  ')[1] for line in checksums] == [
        'bundle.lblx',
        'data_nicmos_raw/collection_data_nicmos_raw.lblx',
        'data_nicmos_raw/visit_01/n4wl01xdq_raw.lblx',
    ]

    transfers = [line.split() for line in
                 (program_dir / run_validation.TM_FNAME).read_text().splitlines()]
    assert transfers == [
        ['urn:nasa:pds:hst_07885::1.0', 'bundle.lblx'],
        ['urn:nasa:pds:hst_07885:data_nicmos_raw::1.0',
         'data_nicmos_raw/collection_data_nicmos_raw.lblx'],
        ['urn:nasa:pds:hst_07885:data_nicmos_raw:n4wl01xdq_raw::1.0',
         'data_nicmos_raw/visit_01/n4wl01xdq_raw.lblx'],
    ]


def test_manifests_leave_out_invisible_files(tmp_path, monkeypatch):
    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    bundle = tmp_path / 'hst_07885-deliverable' / 'hst_07885'
    _write(bundle / 'bundle.lblx')
    _write(bundle / '.DS_Store')
    _write(bundle / 'data_nicmos_raw' / '.DS_Store')
    _write(bundle / 'data_nicmos_raw' / 'visit_01' / 'n4wl01xdq_raw.lblx')
    _write(bundle / 'data_nicmos_raw' / 'visit_01' / '._n4wl01xdq_raw.lblx')
    _write(bundle / '.Spotlight-V100' / 'Store-V2' / 'store.db')

    run_validation.create_manifest_files(7885, None)

    program_dir = tmp_path / 'hst_07885-deliverable'
    checksums = (program_dir / run_validation.CM_FNAME).read_text().splitlines()
    assert [line.split('  ')[1] for line in checksums] == [
        'bundle.lblx',
        'data_nicmos_raw/visit_01/n4wl01xdq_raw.lblx',
    ]
    transfers = (program_dir / run_validation.TM_FNAME).read_text().splitlines()
    assert [line.split()[1] for line in transfers] == [
        'bundle.lblx',
        'data_nicmos_raw/visit_01/n4wl01xdq_raw.lblx',
    ]


def test_transfer_manifest_gives_context_products_their_own_lidvids(tmp_path,
                                                                    monkeypatch):
    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    bundle = tmp_path / 'hst_07885-deliverable' / 'hst_07885'
    _write(bundle / 'context' / 'collection_context.lblx')
    _write(bundle / 'context' / 'investigation' / 'individual.hst_07885_1.0.lblx')
    _write(bundle / 'context' / 'target' / 'trans-neptunian_object.486958_arrokoth_1.0.lblx')

    run_validation.create_manifest_files(7885, None)

    transfers = [line.split() for line in
                 (tmp_path / 'hst_07885-deliverable' / run_validation.TM_FNAME)
                 .read_text().splitlines()]
    assert transfers == [         # sorted by LIDVID
        ['urn:nasa:pds:context:investigation:individual.hst_07885::1.0',
         'context/investigation/individual.hst_07885_1.0.lblx'],
        ['urn:nasa:pds:context:target:trans-neptunian_object.486958_arrokoth::1.0',
         'context/target/trans-neptunian_object.486958_arrokoth_1.0.lblx'],
        ['urn:nasa:pds:hst_07885:context::1.0', 'context/collection_context.lblx'],
    ]


def test_context_json_is_written_where_validation_reads_it(tmp_path, monkeypatch):
    # create_target_label writes the file and run_validation passes the same path to
    # validate-pdart, whatever the current directory is.
    from hst_pipeline import create_target_label

    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    monkeypatch.chdir(tmp_path)
    create_target_label.create_tmp_context_json(14609, {'inst_id_li': ['COS']})

    expected = tmp_path / 'hst_14609-deliverable' / 'tmp-context-products-14609.json'
    assert expected.is_file()
    assert fs_utils.get_context_products_path(14609) == str(expected)
    assert not list(tmp_path.glob('tmp-context-products-*'))   # not in the cwd

    calls = []
    monkeypatch.setattr(run_validation, 'create_manifest_files', lambda *args: None)
    monkeypatch.setattr(run_validation, 'run', lambda args, **kwargs: calls.append(args))
    run_validation.run_validation(14609)

    assert calls[0][1:] == [str(tmp_path / 'hst_14609-deliverable' / 'hst_14609'),
                            str(tmp_path / 'hst_14609-deliverable'),
                            str(tmp_path / 'hst_14609-deliverable'),
                            str(expected)]
    assert not expected.exists()     # removed after validation


REPORT_WITH_FAILURE = """\
Product Level Validation Results

  FAIL: file:/b/hst_14609/data_cos_x1d/visit_01/x.lblx (urn:x::1.0)
      ERROR  [error.label.schema]   line 134, 42: cvc-complex-type.2.4.a: Invalid content
      ERROR  [error.label.schema]   line 136, 42: cvc-complex-type.2.4.a: Invalid content

  PASS: file:/b/hst_14609/bundle.lblx (urn:y::1.0)
"""

REPORT_WITHOUT_ERRORS = """\
Product Level Validation Results

  PASS: gov.nasa.pds.validate.ValidateLauncher (N/A)
      WARNING  [warning.product_not_registered]   Non-registered context products.

  PASS: file:/b/hst_14609/bundle.lblx (urn:y::1.0)
"""


@pytest.mark.parametrize('report,validate_fails,expected', [
    (REPORT_WITH_FAILURE, True, 2),         # the number of errors in the report
    (REPORT_WITHOUT_ERRORS, False, 0),      # a valid bundle
    (REPORT_WITHOUT_ERRORS, True, 1),       # validate-pdart failed without an ERROR
    (None, True, 1),                        # no report at all
])
def test_run_validation_returns_errors(tmp_path, monkeypatch, report, validate_fails,
                                       expected):
    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    program_dir = tmp_path / 'hst_14609-deliverable'
    program_dir.mkdir()
    if report is not None:
        (program_dir / run_validation.REPORT_FNAME).write_text(report)

    def fake_run(args, **kwargs):
        if validate_fails:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(run_validation, 'create_manifest_files', lambda *args: None)
    monkeypatch.setattr(run_validation, 'run', fake_run)
    assert run_validation.run_validation(14609, pdslogger.NullLogger()) == expected


def _validate_pdart_schemas():
    script = os.path.join(os.path.dirname(run_validation.__file__), 'validate-pdart')
    with open(script) as f:
        text = f.read()
    return script, re.findall(r'\$\{XMLDIR\}/([\w.]+)', text)


def test_validate_pdart_schemas_ship_in_xml():
    script, names = _validate_pdart_schemas()
    assert names
    xml_dir = os.path.join(os.path.dirname(script), 'xml')
    for name in names:
        assert os.path.isfile(os.path.join(xml_dir, name)), name


def test_hst_schema_allows_one_gyro_and_nil_exposure_type():
    # Since HST runs on one gyroscope (mid-2024), GYROMODE can be 1; a blank EXPFLAG makes
    # exposure_type nil. HST dictionary 1.2.0.0 accepts both.
    script, names = _validate_pdart_schemas()
    (xsd,) = [name for name in names if name.startswith('PDS4_HST_') and
              name.endswith('.xsd')]
    root = ET.parse(os.path.join(os.path.dirname(script), 'xml', xsd)).getroot()
    xs = '{http://www.w3.org/2001/XMLSchema}'

    gyro = root.find(f'{xs}simpleType[@name="gyroscope_mode"]')
    assert gyro.find(f'.//{xs}minInclusive').get('value') == '1'

    exposure = root.find(f'.//{xs}element[@name="exposure_type"]')
    assert exposure.get('nillable') == 'true'


# A stand-in for the PDS4 validate tool: it writes the report named by -r as
# $FAKE_REPORT_LINES says, then exits with $FAKE_STATUS
FAKE_VALIDATE = r'''#!/bin/bash
[ "$1" = --version ] && exit 0
while [ $# -gt 0 ]; do
    [ "$1" = -r ] && report="$2"
    shift
done
printf '%b' "$FAKE_REPORT_LINES" > "$report"
exit $FAKE_STATUS
'''


@pytest.mark.parametrize('lines,status,valid,complete', [
    ('  PASS: file:a.lblx\n\nSummary:\n\nEnd of Report\n\n', 0, True, True),
    ('  FAIL: file:a.lblx\n\nSummary:\n\nEnd of Report\n', 1, False, True),
    ('  PASS: file:a.lblx\n  PASS: file:b.lblx\n', 143, False, False),   # killed
])
def test_validate_pdart_keeps_only_a_finished_report(tmp_path, lines, status, valid,
                                                     complete):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    (bin_dir / 'validate').write_text(FAKE_VALIDATE)
    (bin_dir / 'validate').chmod(0o755)
    env = dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}',
               FAKE_REPORT_LINES=lines, FAKE_STATUS=str(status))
    script, _ = _validate_pdart_schemas()

    report = tmp_path / run_validation.REPORT_FNAME
    report.write_text('a previous report')
    proc = subprocess.run([script, str(tmp_path / 'bundle'), str(tmp_path),
                           str(tmp_path), str(tmp_path / 'context.json')],
                          env=env, capture_output=True, text=True)

    assert (proc.returncode == 0) == valid
    partial = tmp_path / (run_validation.REPORT_FNAME + '.part')
    if complete:
        assert report.read_text() == lines.replace('\\n', '\n')
        assert not partial.exists()
    else:
        assert 'did not finish' in proc.stderr
        assert report.read_text() == 'a previous report'    # not replaced
        assert partial.exists()


def test_backup_validation_report(tmp_path, monkeypatch):
    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    program_dir = tmp_path / 'hst_07885-deliverable'

    assert not run_validation.backup_validation_report(7885)

    _write(program_dir / run_validation.REPORT_FNAME, b'old report')
    assert run_validation.backup_validation_report(7885)
    assert not (program_dir / run_validation.REPORT_FNAME).exists()
    (backup,) = (program_dir / 'backups').iterdir()
    assert re.fullmatch(r'validation-report-' + fs_utils.BACKUP_TIME_PATTERN + r'\.txt',
                        backup.name)
    assert backup.read_bytes() == b'old report'


def test_finalize_backs_up_the_report_first(monkeypatch):
    from hst_pipeline import finalize_hst_bundle as fhb

    calls = []
    for name in ('backup_validation_report', 'get_general_label_data',
                 'finalize_hst_document_directory', 'finalize_hst_schema_directory',
                 'finalize_hst_context_directory',
                 'organize_files_from_staging_to_bundles', 'finalize_hst_data_directory',
                 'label_hst_bundle', 'create_target_label', 'run_validation'):
        monkeypatch.setattr(fhb, name,
                            lambda *args, name=name: calls.append(name) or 0)
    fhb.finalize_hst_bundle(7885)
    assert calls[0] == 'backup_validation_report'
    assert calls[-1] == 'run_validation'


def test_labels_cite_the_hst_dictionary_they_are_validated_against():
    from hst_pipeline import hst_helper

    script, names = _validate_pdart_schemas()
    hst_names = {name for name in names if name.startswith('PDS4_HST_')}
    assert hst_names == {f'PDS4_HST_{hst_helper.HST_SHORT_VERSION}.xsd',
                         f'PDS4_HST_{hst_helper.HST_SHORT_VERSION}.sch'}

    template = os.path.join(os.path.dirname(script), 'templates', 'PRODUCT_LABEL.lblx')
    with open(template) as f:
        cited = set(re.findall(r'PDS4_HST_\w+\.(?:xsd|sch)', f.read()))
    assert cited == hst_names

    # The schema collection names the same release: 1M00_1200 is HST 1.2.0.0
    root = ET.parse(os.path.join(os.path.dirname(script), 'xml',
                                 f'PDS4_HST_{hst_helper.HST_SHORT_VERSION}.xsd')).getroot()
    ldd_version = root.get('version').rpartition('.')[0]          # '1.2.0'
    assert hst_helper.HST_LIDVID.endswith(f'_{ldd_version}::1.0')
