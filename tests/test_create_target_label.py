##########################################################################################
# tests/test_create_target_label.py
#
# Tests for the temporary context-products JSON passed to the validator: every context
# product must carry the name and type that the labels use for it.
##########################################################################################

import json
import os

import pytest
from pdstemplate import PdsTemplate

import hst_pipeline
from hst_pipeline import create_target_label as ctl
from hst_pipeline.hst_helper import fs_utils

TEMPLATE_DIR = os.path.join(os.path.dirname(hst_pipeline.__file__), 'templates')


def _read_json(tmp_path, proposal_id):
    path = tmp_path / f'hst_{proposal_id:05}-deliverable' / \
           f'tmp-context-products-{proposal_id:05}.json'
    return {entry['lidvid']: (entry['name'], entry['type'])
            for entry in json.loads(path.read_text())['Product_Context']}


def test_context_json_names_and_types(tmp_path, monkeypatch):
    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    target = {'name': '16 Psyche', 'type': 'Asteroid',
              'alternate_designations': ['(16) Psyche', '16 Psyche', 'NAIF ID 2000016'],
              'formatted_name': '16_psyche', 'formatted_type': 'asteroid',
              'lid': 'urn:nasa:pds:context:target:asteroid.16_psyche'}
    ctl.create_tmp_context_json(5167, {'inst_id_li': ['GHRS', 'WFPC2']}, [target])

    assert _read_json(tmp_path, 5167) == {
        'urn:nasa:pds:context:investigation:individual.hst_05167::1.0':
            (['HST observing program 5167'], ['Individual Investigation']),
        'urn:nasa:pds:context:instrument_host:spacecraft.hst::1.0':
            (['Hubble Space Telescope'], ['Host']),
        'urn:nasa:pds:context:instrument:hst.ghrs::1.0':
            (['HST Goddard High Resolution Spectrograph'], ['Instrument']),
        'urn:nasa:pds:context:instrument:hst.wfpc2::1.0':
            (['Wide Field Planetary Camera 2 for HST'], ['Instrument']),
        # The name and type that the product labels use, and the target label's version
        'urn:nasa:pds:context:target:asteroid.16_psyche::1.0':
            (['16 Psyche', '(16) Psyche', 'NAIF ID 2000016'], ['Asteroid']),
    }



def _write_label(path, lids):
    refs = ''.join(f'<Internal_Reference><lid_reference>{lid}</lid_reference>'
                   '</Internal_Reference>' for lid in lids)
    path.write_text('<Product_Document xmlns="http://pds.nasa.gov/pds4/pds/v1">'
                    f'<Context_Area>{refs}</Context_Area></Product_Document>')


def test_context_json_adds_handbook_instruments(tmp_path, monkeypatch):
    # A handbook covering several instruments refers to each of them, and validate
    # needs every one of them in the JSON, even if the program didn't use it.
    monkeypatch.setitem(fs_utils.__dict__, 'HST_DIR', {'bundles': str(tmp_path)})
    document_dir = tmp_path / 'hst_05167-deliverable' / 'hst_05167' / 'document'
    document_dir.mkdir(parents=True)
    prefix = 'urn:nasa:pds:context:instrument:hst.'
    _write_label(document_dir / 'hst-data-handbook-volume-2.lblx',
                 ['urn:nasa:pds:context:instrument_host:spacecraft.hst',
                  prefix + 'fos', prefix + 'ghrs', prefix + 'hsp', prefix + 'wfpc'])
    _write_label(document_dir / 'wfpc2-data-handbook.lblx',
                 [prefix + 'wfpc2', prefix + 'unknown'])
    # Not a handbook label (no dash), so its references are ignored
    _write_label(document_dir / 'document.lblx', [prefix + 'acs'])

    assert ctl.handbook_instruments(str(document_dir)) == \
        ['FOS', 'GHRS', 'HSP', 'WFPC', 'WFPC2']
    assert ctl.handbook_instruments(str(tmp_path / 'missing')) == []

    ctl.create_tmp_context_json(5167, {'inst_id_li': ['WFPC2']})
    json_data = _read_json(tmp_path, 5167)
    insts = {lidvid: names for (lidvid, (names, types)) in json_data.items()
             if lidvid.startswith(prefix)}
    assert insts == {
        prefix + 'wfpc2::1.0': ['Wide Field Planetary Camera 2 for HST'],
        prefix + 'fos::1.0': ['HST Faint Object Spectrograph'],
        prefix + 'ghrs::1.0': ['HST Goddard High Resolution Spectrograph'],
        prefix + 'hsp::1.0': ['HST High Speed Photometer'],
        prefix + 'wfpc::1.0': ['HST Wide Field/Planetary Camera'],
    }

def test_target_template_version_and_names():
    # The JSON gives the version, name, and type that TARGET_LABEL.lblx writes.
    with open(os.path.join(TEMPLATE_DIR, 'TARGET_LABEL.lblx')) as f:
        text = f.read()
    assert f'<version_id>{ctl.TARGET_LABEL_VID}</version_id>' in text
    assert "<name>$target['name']$</name>" in text
    assert "<type>$target['type']$</type>" in text


def test_pds_target_files_retries(monkeypatch):
    # The PDS server once timed out finalize for two programs; it is now retried
    from hst_pipeline.hst_helper import query_utils
    monkeypatch.setattr(query_utils, 'RETRY_WAITS', (0,))
    calls = []
    class _Response:
        text = ('<a href="planet.uranus_1.3.xml">planet.uranus_1.3.xml</a>'
                '<a href="satellite.titan_1.1.xml">satellite.titan_1.1.xml</a>')
        def raise_for_status(self):
            pass
    def get(url, timeout):
        calls.append((url, timeout))
        if len(calls) == 1:
            raise ctl.requests.exceptions.ConnectTimeout('timed out')
        return _Response()
    monkeypatch.setattr(ctl.requests, 'get', get)
    assert ctl.pds_target_files() == ['planet.uranus_1.3.xml', 'satellite.titan_1.1.xml']
    assert calls == [(ctl.PDS_URL, ctl.PDS_URL_TIMEOUT)] * 2


def test_create_target_label_once_per_lid(monkeypatch):
    # A target identified twice, with different alternate designations, gets one label.
    class _Response:
        text = '<a href="planet.uranus_1.3.xml">planet.uranus_1.3.xml</a>'
        def raise_for_status(self):
            pass

    monkeypatch.setattr(ctl.requests, 'get', lambda url, timeout: _Response())
    labels = []
    monkeypatch.setattr(ctl, 'create_collection_label',
                        lambda p_id, col, data, filename, *args: labels.append(filename))
    added = []
    monkeypatch.setattr(ctl, 'create_tmp_context_json',
                        lambda p_id, data, targs: added.extend(targs))

    prefix = 'urn:nasa:pds:context:target:'
    system = {'name': 'Uranus System', 'type': 'Planetary System',
              'alternate_designations': [], 'lid': prefix + 'planetary_system.uranus_system'}
    system2 = {**system, 'alternate_designations': ['Uranian System']}
    uranus = {'name': 'Uranus', 'type': 'Planet', 'alternate_designations': [],
              'lid': prefix + 'planet.uranus'}
    data_dict = {'target_identifications': [system, uranus, system2],
                 'label_date': '2026-11-24'}
    ctl.create_target_label(12245, data_dict, None)

    assert labels == ['target/planetary_system.uranus_system_1.0.lblx']
    assert added == [system]


@pytest.mark.parametrize('description', ['', 'A comet discovered in 2019. ' * 6])
def test_target_label_description_is_indented_inside_target(description):
    # <description> is a child of <Target>, so it's indented like <name> and <type>, and
    # its text one level further, every line of it.
    template = PdsTemplate(os.path.join(TEMPLATE_DIR, ctl.TARGET_LABEL_TEMPLATE))
    target = {'name': '2I/Borisov', 'type': 'Comet', 'alternate_designations': [],
              'lid': 'urn:nasa:pds:context:target:comet.2i_borisov',
              'description': description}
    lines = template.generate({'target': target, 'label_date': '2026-12-26'}).split('\n')
    body = lines[lines.index('    <Target>') + 1:lines.index('    </Target>')]
    if description:
        assert body[2] == '        <description>'
        assert body[-1] == '        </description>'
        text = body[3:-1]
        assert len(text) > 1
        assert all(line.startswith(' ' * 12) and line[12] != ' ' for line in text)
    else:
        assert body[2:] == ['        <description>none</description>']


@pytest.mark.parametrize('template', ['PRODUCT_LABEL.lblx',
                                      'PRODUCT_COLLECTION_LABEL.lblx',
                                      'BUNDLE_LABEL.lblx'])
def test_templates_use_the_investigation_name_and_type(template):
    # If a template's wording changes, the JSON must change with it.
    with open(os.path.join(TEMPLATE_DIR, template)) as f:
        text = f.read()
    assert f'<name>{ctl.INVESTIGATION_NAME_FMT.format("$prop_id$")}</name>' in text
    assert f'<type>{ctl.INVESTIGATION_TYPE}</type>' in text


def test_product_template_uses_the_host_and_instrument_types():
    with open(os.path.join(TEMPLATE_DIR, 'PRODUCT_LABEL.lblx')) as f:
        text = f.read()
    assert f'<name>{ctl.HOST_NAME}</name>' in text
    assert f'<type>{ctl.HOST_TYPE}</type>' in text
    assert f'<type>{ctl.INSTRUMENT_TYPE}</type>' in text
