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
