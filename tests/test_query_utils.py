import http.server
import os
import socket
import socketserver
import threading
import time

import pytest
import requests
from unittest import mock
from astropy.table import Table
from astroquery.exceptions import RemoteServiceError
from hst_pipeline.hst_helper import query_utils


LOCALHOST = 'http://127.0.0.1:'


@pytest.fixture(autouse=True)
def no_waits_and_no_network(monkeypatch):
    """Retry without waiting, and fail any test that would reach a server other than one
    of its own on localhost."""
    monkeypatch.setattr(query_utils, 'RETRY_WAITS', (0,))
    session_get = requests.Session.get
    def get(url, *args, **kwargs):
        assert url.startswith(LOCALHOST), f'test tried to use the network: {url}'
        with requests.Session() as session:
            return session_get(session, url, *args, **kwargs)
    def guarded_session_get(self, url, *args, **kwargs):
        assert url.startswith(LOCALHOST), f'test tried to use the network: {url}'
        return session_get(self, url, *args, **kwargs)
    monkeypatch.setattr(requests, 'get', get)
    monkeypatch.setattr(requests.Session, 'get', guarded_session_get)


def make_obs_table():
    """An observation table mixing moving and fixed targets of several instruments."""
    return Table({'obs_id': ['w1', 'w2', 'f1', 'h1', 's1'],
                  'instrument_name': ['WFC3/UVIS', 'WFC3/IR', 'FGS', 'HSP/UNK/VIS',
                                      'STIS/CCD'],
                  'mtFlag': [True, False, False, False, False]})

# Patch Observations and logger globally
@pytest.fixture(autouse=True)
def patch_obs_and_logger(monkeypatch):
    class FakeObs:
        @staticmethod
        def query_criteria(**kwargs):
            FakeObs.kwargs = kwargs
            return make_obs_table()
        @staticmethod
        def get_product_list(table):
            return table
        @staticmethod
        def download_products(table, download_dir=None):
            FakeObs.downloaded = (table, download_dir)
    monkeypatch.setattr(query_utils, 'Observations', FakeObs)
    class FakeLogger:
        def __init__(self): self.messages = []
        def info(self, msg): self.messages.append(msg)
        def warn(self, msg): self.messages.append(msg)
        def exception(self, e): self.messages.append(str(e))
    monkeypatch.setattr(query_utils.pdslogger, 'EasyLogger', FakeLogger)


def test_ymd_tuple_to_mjd(monkeypatch):
    monkeypatch.setattr(query_utils.julian, 'day_from_ymd', lambda y, m, d: 2450000)
    monkeypatch.setattr(query_utils.julian, 'mjd_from_day', lambda days: days - 2400000.5)
    assert query_utils.ymd_tuple_to_mjd((2000, 1, 1)) == 50000 - 0.5


def test_query_mast_slice_success(monkeypatch):
    logger = query_utils.pdslogger.EasyLogger()
    result = query_utils.query_mast_slice(proposal_id='12345', instrument='WFC3', logger=logger, max_retries=1)
    assert list(result['obs_id']) == ['w1', 'f1', 'h1']
    assert 'Query MAST: run query_mast_slice' in logger.messages


def test_release_range_comes_from_end_date():
    # tests/conftest.py limits the tests to data released before 2025.
    from hst_pipeline.hst_helper import END_DATE, START_DATE
    assert END_DATE == (2025, 1, 1)
    query_utils.query_mast_slice(proposal_id='17739', max_retries=1)
    start, end = query_utils.Observations.kwargs['t_obs_release']
    assert start == query_utils.ymd_tuple_to_mjd(START_DATE)
    assert end == query_utils.ymd_tuple_to_mjd((2025, 1, 1))


def test_query_mast_slice_proposal_keeps_fgs_and_hsp():
    # For a proposal, MAST is queried without mtFlag; moving targets plus every FGS
    # and HSP observation are kept.
    result = query_utils.query_mast_slice(proposal_id='8105', max_retries=1)
    assert 'mtFlag' not in query_utils.Observations.kwargs
    assert query_utils.Observations.kwargs['proposal_id'] == '08105'
    assert list(result['obs_id']) == ['w1', 'f1', 'h1']


def test_query_mast_slice_without_proposal_requires_moving_target():
    # A broad query still asks MAST for moving targets only, and is not filtered here.
    result = query_utils.query_mast_slice(instrument='FGS', max_retries=1)
    assert query_utils.Observations.kwargs['mtFlag'] is True
    assert len(result) == 5


def test_is_retrievable_row():
    rows = {row['obs_id']: row for row in make_obs_table()}
    assert query_utils.is_retrievable_row(rows['w1'])
    assert not query_utils.is_retrievable_row(rows['w2'])
    assert query_utils.is_retrievable_row(rows['f1'])
    assert query_utils.is_retrievable_row(rows['h1'])
    assert not query_utils.is_retrievable_row(rows['s1'])
    masked = Table({'instrument_name': ['FOS/BL'], 'mtFlag': [True]}, masked=True)
    masked['mtFlag'].mask = [True]
    assert not query_utils.is_retrievable_row(masked[0])


# (proposal_id, proposal_type, instrument, mtFlag, target_name, target_classification,
#  retrieved), from MAST, except that the HSP observation is made unflagged
TYPED_OBSERVATIONS = [
    ('6621',  'GO',       'WFPC2', True,  'TEMPEL-TUTTLE', 'COMET 55P/TEMPEL-TUTTLE',
     True),
    ('1478',  'OV/WFC',   'WFPC',  True,  'ANTISUN', 'CALIBRATION;ANTISUN;',  False),
    ('3069',  'OV/HSP',   'HSP',   False, 'ASLAG',   'CALIBRATION;ANTISUN',   False),
    ('4123',  'CAL/FOS',  'FOS',   True,  'WD0501+527',
     'CALIBRATION;FLAT FIELD;PHOTOMETR', False),
    ('8800',  'CAL/WF2',  'WFPC2', True,  'SLEW-31', 'OTHER; SLEW WHILE EXPOSING',
     False),
    ('11055', 'CAL/ACS',  'ACS',   True,  'SATURN07', 'PLANET; SATURN',       True),
    ('5591',  'CAL/HRS',  'GHRS',  True,  'IO', 'SOLAR SYSTEM;SATELLITE IO',  True),
    ('2145',  'SV/OLT',   'FOS',   True,  'TITAN', 'SOLAR SYSTEM;SATELLITE TITAN',
     True),
    ('5483',  'ENG/MT',   'FGS',   True,  '3361-ORPHEUS', 'SOLAR SYSTEM;ASTEROID 3361',
     True),
    ('10461', 'ENG/ACS',  'ACS',   True,  'MARS05', 'PLANET; MARS',           True),
    ('99999', 'SM3/ACS',  'ACS',   True,  'DARK', '--',                       False),
]


def make_typed_obs_table():
    """An observation table of the TYPED_OBSERVATIONS."""
    columns = list(zip(*TYPED_OBSERVATIONS))
    return Table({'obs_id': [f'o{n}' for n in range(len(TYPED_OBSERVATIONS))],
                  'proposal_id': columns[0],
                  'proposal_type': columns[1],
                  'instrument_name': columns[2],
                  'mtFlag': columns[3],
                  'target_name': columns[4],
                  'target_classification': columns[5]})


def _retrieved_proposals():
    return [obs[0] for obs in TYPED_OBSERVATIONS if obs[-1]]


@pytest.mark.parametrize('proposal_type,is_test', [
    ('GO', False), ('GO/DD', False), ('GTO/OS', False), ('SNAP', False),
    ('HASP', False), ('NASA', False), ('AUG', False), ('RPT/GO', False),
    ('EROS', False),
    ('OV', True), ('OV/WFC', True), ('ov/hsp', True), ('CAL/FOS', True),
    ('SV/OLT', True), ('ENG/MT', True), ('SMOV/STIS', True),
    # MAST names servicing mission orbital verification by the servicing mission
    ('SM2/STIS', True), ('SM3/ACS', True), ('SM4/WFC3', True), ('SMC/FOS', True),
    ('SME/OTA', True),
])
def test_is_test_proposal_row(proposal_type, is_test):
    row = Table({'proposal_type': [proposal_type]})[0]
    assert query_utils.is_test_proposal_row(row) is is_test


@pytest.mark.parametrize('classification,expected', [
    ('PLANET; SATURN', True),
    ('PLANET JUPITER', True),
    ('DWARF-PLANET; PLUTO SYSTEM', True),
    ('SATELLITE; IO', True),
    ('SOLAR SYSTEM;ASTEROID 3361', True),
    ('ASTEROID; COLD CLASSICAL KUIPER BELT OBJECT', True),
    ('COMET 46P/WIRTANEN', True),
    ('RING SATURN', True),
    ('FEATURE JUPITER', True),
    ('TORUS', True),
    ('OFFSET; PLANET MARS', True),
    ('CALIBRATION;ANTISUN', False),
    ('CALIBRATION;FLAT FIELD;PHOTOMETR', False),
    ('OTHER; SLEW WHILE EXPOSING', False),
    ('STAR; PLANETARY NEBULA', False),
    ('GALAXY', False),
    ('--', False),
])
def test_is_solar_system_classification(classification, expected):
    row = Table({'target_classification': [classification]})[0]
    assert query_utils.is_solar_system_classification(row) is expected


def test_missing_or_masked_values():
    # A row without proposal_type is never rejected; one without a classification is
    # rejected only if it belongs to a test program
    assert not query_utils.is_rejected_test_row(make_obs_table()[0])
    table = Table({'proposal_type': ['GO', 'CAL/FOS'],
                   'target_classification': ['PLANET; MARS', 'PLANET; MARS']},
                  masked=True)
    table['proposal_type'].mask = [True, False]
    table['target_classification'].mask = [False, True]
    assert not query_utils.is_rejected_test_row(table[0])
    assert query_utils.is_rejected_test_row(table[1])


def test_science_programs_are_never_rejected_here():
    row = Table({'proposal_type': ['GO'],
                 'target_classification': ['CALIBRATION;ANTISUN']})[0]
    assert not query_utils.is_rejected_test_row(row)


def test_remove_rejected_test_rows_logs_each_proposal():
    logger = query_utils.pdslogger.EasyLogger()
    table = make_typed_obs_table()
    result = query_utils.remove_rejected_test_rows(table, logger)
    assert list(result['proposal_id']) == _retrieved_proposals()
    assert len(table) == len(TYPED_OBSERVATIONS)       # the original is untouched
    assert ('Skip proposal 1478 (OV/WFC) observations of targets other than solar '
            'system bodies: ANTISUN' in logger.messages)
    assert len([m for m in logger.messages if m.startswith('Skip proposal')]) == 5


@pytest.mark.parametrize('proposal_id', [None, '1478'])
def test_query_mast_slice_rejects_test_observations(monkeypatch, proposal_id):
    # Rejected both in broad queries (hst-query-moving-targets) and in the queries of a
    # single proposal (hst-query-products, hst-retrieve-visit), FGS and HSP included
    table = make_typed_obs_table()
    class TypedObs:
        @staticmethod
        def query_criteria(**kwargs):
            return table
    monkeypatch.setattr(query_utils, 'Observations', TypedObs)
    result = query_utils.query_mast_slice(proposal_id=proposal_id, max_retries=1)
    assert list(result['proposal_id']) == _retrieved_proposals()


def test_query_mast_slice_rejecting_every_row(monkeypatch):
    table = make_typed_obs_table()[1:2]
    class TypedObs:
        @staticmethod
        def query_criteria(**kwargs):
            return table
    monkeypatch.setattr(query_utils, 'Observations', TypedObs)
    assert len(query_utils.query_mast_slice(proposal_id='1478', max_retries=1)) == 0


@pytest.mark.parametrize('classification,expected', [
    ('GALAXY;', True),                 # 3C 47 in 03858, flagged as moving
    ('GALAXY; SEYFERT', True),
    ('QSO', True),
    ('EXTRAGALACTIC; CLUSTER OF GALAXIES', True),
    ('STAR;K III-I;', False),          # occulted stars of HSP programs, e.g., 01083
    ('CALIBRATION;ASTROMETRIC', False),
    ('OFFSET; URANUS', False),
    ('PLANET; SATURN', False),
    ('--', False),
])
def test_is_extragalactic_row(classification, expected):
    row = Table({'target_classification': [classification]})[0]
    assert query_utils.is_extragalactic_row(row) is expected


def _extragalactic_table():
    return Table({'obs_id': ['y12b02010', 'v0zf04010', 'w1'],
                  'proposal_id': ['3858', '1083', '6621'],
                  'proposal_type': ['GO/DD', 'GTO/HSP', 'GO'],
                  'instrument_name': ['FOS/BL', 'HSP/UNK/VIS', 'WFPC2'],
                  'mtFlag': [True, False, True],
                  'target_name': ['3C47-0', 'U102', 'TEMPEL-TUTTLE'],
                  'target_classification': ['GALAXY;', 'STAR;K III-I;',
                                            'COMET 55P/TEMPEL-TUTTLE']})


def test_remove_extragalactic_rows_logs_each_proposal():
    logger = query_utils.pdslogger.EasyLogger()
    table = _extragalactic_table()
    result = query_utils.remove_extragalactic_rows(table, logger)
    assert list(result['proposal_id']) == ['1083', '6621']
    assert len(table) == 3                              # the original is untouched
    assert logger.messages == ['Skip proposal 3858 observations of extragalactic '
                               'targets: 3C47-0 (GALAXY;)']


def test_remove_extragalactic_rows_keeps_a_table_without_them():
    table = _extragalactic_table()[1:]
    assert query_utils.remove_extragalactic_rows(table) is table


@pytest.mark.parametrize('proposal_id', [None, '3858'])
def test_query_mast_slice_rejects_extragalactic_observations(monkeypatch, proposal_id):
    # Whatever the kind of program: 03858 is a GO program, not a test program
    table = _extragalactic_table()
    class Obs:
        @staticmethod
        def query_criteria(**kwargs):
            return table
    monkeypatch.setattr(query_utils, 'Observations', Obs)
    result = query_utils.query_mast_slice(proposal_id=proposal_id, max_retries=1)
    assert '3858' not in list(result['proposal_id'])
    assert '6621' in list(result['proposal_id'])


def test_query_mast_slice_retry(monkeypatch):
    class FailingObs:
        tries = 0
        @staticmethod
        def query_criteria(**kwargs):
            FailingObs.tries += 1
            if FailingObs.tries < 2:
                raise ConnectionError('fail')
            return make_obs_table()
    monkeypatch.setattr(query_utils, 'Observations', FailingObs)
    logger = query_utils.pdslogger.EasyLogger()
    result = query_utils.query_mast_slice(proposal_id='12345', instrument='WFC3', logger=logger, max_retries=2)
    assert len(result) == 3
    assert any('retry' in m for m in logger.messages)


def test_query_mast_slice_failure(monkeypatch):
    class FailingObs:
        @staticmethod
        def query_criteria(**kwargs):
            raise ConnectionError('fail')
    monkeypatch.setattr(query_utils, 'Observations', FailingObs)
    logger = query_utils.pdslogger.EasyLogger()
    with pytest.raises(RuntimeError):
        query_utils.query_mast_slice(proposal_id='12345', instrument='WFC3', logger=logger, max_retries=1)
    # Removed attribute check, as it is not set on the real Observations


def test_filter_table():
    class FakeTable:
        def __init__(self, rows): self._rows = rows
        def __iter__(self): return iter(self._rows)
        def copy(self): return FakeTable(list(self._rows))
        def remove_rows(self, to_delete):
            for i in sorted(to_delete, reverse=True):
                del self._rows[i]
    table = FakeTable([1, 2, 3, 4])
    result = query_utils.filter_table(lambda x: x % 2 == 0, table)
    assert result._rows == [2, 4]


def test_is_accepted_instrument_letter_code(monkeypatch):
    monkeypatch.setitem(query_utils.__dict__, 'ACCEPTED_LETTER_CODES', {'a', 'b'})
    row = {'obs_id': 'a123'}
    assert query_utils.is_accepted_instrument_letter_code(row)
    row = {'obs_id': 'c123'}
    assert not query_utils.is_accepted_instrument_letter_code(row)


def test_is_accepted_instrument_suffix(monkeypatch):
    monkeypatch.setitem(query_utils.__dict__, 'ACCEPTED_SUFFIXES', {'WFC3': {'flt', 'raw'}})
    monkeypatch.setitem(query_utils.__dict__, 'INSTRUMENT_FROM_LETTER_CODE', {'j': 'WFC3'})
    monkeypatch.setattr(query_utils, 'get_suffix', lambda row: 'flt')
    monkeypatch.setattr(query_utils, 'get_instrument_id_from_table_row', lambda row: 'WFC3')
    row = {'obs_id': 'j123', 'productSubGroupDescription': 'flt',
           'productFilename': 'j123_flt.fits'}
    assert query_utils.is_accepted_instrument_suffix(row)
    monkeypatch.setattr(query_utils, 'get_instrument_id_from_table_row', lambda row: None)
    assert not query_utils.is_accepted_instrument_suffix(row)


def test_is_trl_suffix(monkeypatch):
    monkeypatch.setattr(query_utils, 'get_suffix', lambda row: 'trl')
    row = {'productSubGroupDescription': 'trl'}
    assert query_utils.is_trl_suffix(row)
    monkeypatch.setattr(query_utils, 'get_suffix', lambda row: 'flt')
    assert not query_utils.is_trl_suffix(row)


def test_is_targeted_visit(monkeypatch):
    monkeypatch.setattr(query_utils, 'get_format_term', lambda fn: 'ipppssoot')
    monkeypatch.setattr(query_utils, 'get_visit', lambda ft: '01')
    row = {'productFilename': 'ipppssoot_flt.fits'}
    assert query_utils.is_targeted_visit(row, '01')
    assert not query_utils.is_targeted_visit(row, '02')


def test_get_instrument_id_from_table_row(monkeypatch):
    monkeypatch.setitem(query_utils.__dict__, 'INSTRUMENT_FROM_LETTER_CODE', {'j': 'WFC3'})
    row = {'obs_id': 'j123'}
    assert query_utils.get_instrument_id_from_table_row(row) == 'WFC3'
    row = {'obs_id': 'x123'}
    assert query_utils.get_instrument_id_from_table_row(row) is None


def test_get_suffix(monkeypatch):
    row = {'productSubGroupDescription': 'flt', 'productFilename': 'ipppssoot_flt.fits'}
    assert query_utils.get_suffix(row) == 'flt'
    row = {'productSubGroupDescription': '--', 'productFilename': 'ipppssoot_flt.fits'}
    assert query_utils.get_suffix(row) == 'flt'


def test_get_filtered_products(monkeypatch):
    class FakeTable:
        def __init__(self): self.called = []
        def copy(self): return self
        def remove_rows(self, to_delete): self.called.append(('remove', to_delete))
        def __iter__(self): return iter([])  # Make it iterable
    class FakeObs:
        @staticmethod
        def get_product_list(table): return table
    monkeypatch.setattr(query_utils, 'Observations', FakeObs)
    monkeypatch.setattr(query_utils, 'filter_table', lambda pred, table: table)
    monkeypatch.setattr(query_utils, 'is_targeted_visit', lambda row, visit: row.get('visit') == visit)
    table = FakeTable()
    result = query_utils.get_filtered_products(table, visit='01')
    assert result is table


def test_get_trl_products(monkeypatch):
    class FakeObs:
        @staticmethod
        def get_product_list(table): return table
    monkeypatch.setattr(query_utils, 'Observations', FakeObs)
    monkeypatch.setattr(query_utils, 'filter_table', lambda pred, table: table)
    table = object()
    result = query_utils.get_trl_products(table)
    assert result is table


def test_tmp_download_filename():
    row = {'productFilename': 'j8hp01a1q_trl.fits'}
    assert query_utils.tmp_download_filename(row) == 'tmp_j8hp01a1q_trl.fits'


def test_download_files(monkeypatch):
    class FakeLogger:
        def __init__(self): self.messages = []
        def warn(self, msg): self.messages.append(msg)
        def info(self, msg): self.messages.append(msg)
        def exception(self, e): self.messages.append(str(e))
    monkeypatch.setattr(query_utils, 'os', mock.Mock())
    monkeypatch.setattr(query_utils, 'Observations', mock.Mock())
    logger = FakeLogger()
    # Empty table
    query_utils.download_files([], '/tmp/dir', logger=logger)
    assert 'Empty result from MAST query' in logger.messages
    # Non-empty table, not testing
    query_utils.download_files([1], '/tmp/dir', logger=logger, testing=True)
    assert 'Downloading files to /tmp/dir' in logger.messages


def test_download_files_overwrites_existing_with_filename_fn(tmp_path, monkeypatch):
    # A file at the download path that is not the size MAST lists is downloaded again
    calls = []

    def fake_download_mast_file(uri, local_path, expected_size=None, session=None):
        calls.append((uri, local_path, expected_size))
        with open(local_path, 'w') as f:
            f.write('new')

    monkeypatch.setattr(query_utils, 'download_mast_file', fake_download_mast_file)

    row = {
        'obs_collection': 'HST',
        'obs_id': 'obs1',
        'productFilename': 'file.trl',
        'dataURI': 'mast:HST/product/file.trl',
        'size': 3,
    }
    product_dir = tmp_path / 'mastDownload' / 'HST' / 'obs1'
    product_dir.mkdir(parents=True)
    existing = product_dir / 'tmp_file.trl'
    existing.write_text('older')

    assert query_utils.download_files(
        [row], str(tmp_path), filename_fn=lambda r: f'tmp_{r["productFilename"]}'
    ) == 1

    assert existing.read_text() == 'new'
    assert calls == [('mast:HST/product/file.trl', str(existing), 3)]


def test_rename_tmp_prefixed_downloads_overwrites_existing(tmp_path):
    base = tmp_path / 'mastDownload' / 'HST' / 'obs1'
    base.mkdir(parents=True)
    (base / 'file.trl').write_text('old')
    (base / 'tmp_file.trl').write_text('new')
    query_utils.rename_tmp_prefixed_downloads(str(tmp_path))
    assert not (base / 'tmp_file.trl').exists()
    assert (base / 'file.trl').read_text() == 'new'


def test_rename_tmp_prefixed_downloads(tmp_path):
    base = tmp_path / 'mastDownload' / 'HST' / 'obs1'
    base.mkdir(parents=True)
    src = base / 'tmp_file.trl'
    src.write_text('data')
    query_utils.rename_tmp_prefixed_downloads(str(tmp_path))
    assert not src.exists()
    assert (base / 'file.trl').read_text() == 'data'


def test_rename_tmp_prefixed_downloads_skips_non_prefixed(tmp_path):
    base = tmp_path / 'mastDownload' / 'HST' / 'obs1'
    base.mkdir(parents=True)
    f = base / 'file.trl'
    f.write_text('data')
    query_utils.rename_tmp_prefixed_downloads(str(tmp_path))
    assert f.read_text() == 'data'


##########################################################################################
# Retries
##########################################################################################

def _http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.exceptions.HTTPError(f'{status} error', response=response)


@pytest.mark.parametrize('error,expected', [
    (requests.exceptions.ReadTimeout('read timed out'), True),
    (requests.exceptions.ConnectionError('connection reset'), True),
    (requests.exceptions.ChunkedEncodingError('truncated'), True),
    (RemoteServiceError('MAST is busy'), True),
    (query_utils.IncompleteDownloadError('short file'), True),
    (TimeoutError('timed out'), True),
    (ConnectionError('refused'), True),
    (_http_error(503), True),
    (_http_error(429), True),
    (_http_error(404), False),
    (ValueError('bad'), False),
])
def test_is_retryable(error, expected):
    assert query_utils.is_retryable(error) == expected


class _Flaky:
    """A function that raises the given errors in turn, then returns 'done'."""
    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0
    def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return 'done'


def test_with_retries_succeeds_after_failures(monkeypatch):
    monkeypatch.setattr(query_utils, 'RETRY_WAITS', (10, 30))
    sleeps = []
    monkeypatch.setattr(query_utils.time, 'sleep', sleeps.append)
    func = _Flaky(requests.exceptions.ReadTimeout('stalled'),
                  RemoteServiceError('busy'),
                  requests.exceptions.ConnectionError('reset'))
    logger = query_utils.pdslogger.EasyLogger()
    assert query_utils.with_retries(func, 'MAST query', logger, max_retries=5) == 'done'
    assert func.calls == 4
    assert sleeps == [10, 30, 30]       # the last wait repeats
    assert sum('retry #' in m for m in logger.messages) == 3


def test_with_retries_gives_up(monkeypatch):
    func = _Flaky(*[requests.exceptions.ReadTimeout(f'stall {k}') for k in range(5)])
    with pytest.raises(requests.exceptions.ReadTimeout, match='stall 2'):
        query_utils.with_retries(func, 'MAST query', max_retries=3)
    assert func.calls == 3


def test_with_retries_does_not_retry_a_missing_file():
    func = _Flaky(_http_error(404))
    with pytest.raises(requests.exceptions.HTTPError):
        query_utils.with_retries(func, 'Download', max_retries=5)
    assert func.calls == 1


def test_with_retries_does_not_catch_other_errors():
    func = _Flaky(ValueError('bug'))
    with pytest.raises(ValueError):
        query_utils.with_retries(func, 'MAST query', max_retries=5)
    assert func.calls == 1


def test_query_mast_slice_retries_astroquery_errors(monkeypatch):
    # The errors MAST queries actually raise, which are not the built-in ConnectionError
    # or TimeoutError
    flaky = _Flaky(requests.exceptions.ReadTimeout('stalled'), RemoteServiceError('busy'))
    class FlakyObs:
        @staticmethod
        def query_criteria(**kwargs):
            flaky()
            return make_obs_table()
    monkeypatch.setattr(query_utils, 'Observations', FlakyObs)
    assert len(query_utils.query_mast_slice(proposal_id='12345', max_retries=3)) == 3
    assert flaky.calls == 3


def test_query_mast_slice_reports_the_last_error(monkeypatch):
    class FailingObs:
        @staticmethod
        def query_criteria(**kwargs):
            raise requests.exceptions.ReadTimeout('stalled')
    monkeypatch.setattr(query_utils, 'Observations', FailingObs)
    with pytest.raises(RuntimeError, match='after 2 attempt.*ReadTimeout: stalled'):
        query_utils.query_mast_slice(proposal_id='12345', max_retries=2)


def test_get_product_list_retries(monkeypatch):
    flaky = _Flaky(requests.exceptions.ConnectionError('reset'))
    class FlakyObs:
        @staticmethod
        def get_product_list(table):
            flaky()
            return table
    monkeypatch.setattr(query_utils, 'Observations', FlakyObs)
    assert query_utils.get_product_list('table') == 'table'
    assert flaky.calls == 2


##########################################################################################
# Downloads
##########################################################################################

class _FakeResponse:
    """A streamed response yielding the given chunks; an exception among them is raised
    when reached."""
    def __init__(self, chunks, status=200):
        self.chunks = chunks
        self.status_code = status
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def raise_for_status(self):
        if self.status_code >= 400:
            raise _http_error(self.status_code)
    def iter_content(self, chunk_size):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


class _FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
    def get(self, url, stream, timeout):
        self.requests.append((url, stream, timeout))
        return self.responses.pop(0)


def test_download_mast_file(tmp_path):
    path = str(tmp_path / 'tmp_u3es1001t_c0m.fits')
    session = _FakeSession(_FakeResponse([b'abc', b'de']))
    query_utils.download_mast_file('mast:HST/product/u3es1001t_c0m.fits', path, 5,
                                   session)
    assert open(path, 'rb').read() == b'abcde'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['tmp_u3es1001t_c0m.fits']
    assert session.requests == [
        ('https://mast.stsci.edu/api/v0.1/Download/file'
         '?uri=mast:HST/product/u3es1001t_c0m.fits', True, query_utils.DOWNLOAD_TIMEOUT)
    ]


@pytest.mark.parametrize('chunks,error', [
    ([b'abc'], query_utils.IncompleteDownloadError),            # short file
    ([b'abc', requests.exceptions.ConnectionError('read timed out')],   # stalled
     requests.exceptions.ConnectionError),
])
def test_download_mast_file_leaves_nothing_on_failure(tmp_path, chunks, error):
    path = str(tmp_path / 'tmp_file.fits')
    with pytest.raises(error):
        query_utils.download_mast_file('mast:HST/product/file.fits', path, 5,
                                       _FakeSession(_FakeResponse(chunks)))
    assert list(tmp_path.iterdir()) == []


class _StallingHandler(http.server.BaseHTTPRequestHandler):
    """Sends the headers and part of the body of a 10-byte file, then goes silent."""
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Length', '10')
        self.end_headers()
        self.wfile.write(b'abc')
        self.wfile.flush()
        time.sleep(3)
    def log_message(self, *args):
        pass


def test_download_mast_file_times_out_on_a_stalled_server(tmp_path, monkeypatch):
    # The download that once hung for hours now gives up when the server goes silent
    # TCPServer, not HTTPServer, which looks up the host's name and can take seconds
    server = socketserver.TCPServer(('127.0.0.1', 0), _StallingHandler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    monkeypatch.setattr(query_utils, 'MAST_DOWNLOAD_URL',
                        f'{LOCALHOST}{server.server_address[1]}/download')
    monkeypatch.setattr(query_utils, 'DOWNLOAD_TIMEOUT', (5, 0.5))
    path = str(tmp_path / 'tmp_file.fits')
    start = time.monotonic()
    with pytest.raises((requests.exceptions.ConnectionError, socket.timeout)):
        query_utils.download_mast_file('mast:HST/product/file.fits', path)
    assert time.monotonic() - start < 2.5
    assert list(tmp_path.iterdir()) == []
    thread.join(timeout=5)
    server.server_close()


class _SilentHandler(http.server.BaseHTTPRequestHandler):
    """Accepts the request, then sends nothing, as MAST did to a query that hung for
    hours."""
    def do_GET(self):
        time.sleep(3)
    def log_message(self, *args):
        pass


def test_query_session_times_out_on_a_silent_server():
    # A request sent without a timeout, as astroquery sends its queries, gives up when the
    # server says nothing, with an error that with_retries retries
    server = socketserver.TCPServer(('127.0.0.1', 0), _SilentHandler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    with requests.Session() as session:
        query_utils.set_query_timeout(session, (5, 0.5))
        start = time.monotonic()
        with pytest.raises(requests.exceptions.ReadTimeout) as error:
            session.get(f'{LOCALHOST}{server.server_address[1]}/query')
        assert time.monotonic() - start < 2.5
    assert query_utils.is_retryable(error.value)
    thread.join(timeout=5)
    server.server_close()


def test_mast_query_session_has_query_timeout():
    # The autouse fixture replaces query_utils.Observations, so check astroquery's own
    from astroquery.mast import Observations
    for url in ('https://mast.stsci.edu/portal/Mashup/Mashup.asmx/invoke',
                'http://mast.stsci.edu/'):
        adapter = Observations._session.get_adapter(url)
        assert isinstance(adapter, query_utils.TimeoutHTTPAdapter)
        assert adapter.timeout == query_utils.QUERY_TIMEOUT


@pytest.mark.parametrize('timeout, expected', [(None, (1, 2)), (7, 7), ((3, 4), (3, 4))])
def test_timeout_adapter_keeps_a_given_timeout(timeout, expected):
    adapter = query_utils.TimeoutHTTPAdapter((1, 2))
    with mock.patch.object(requests.adapters.HTTPAdapter, 'send') as send:
        adapter.send('request', timeout=timeout)
    send.assert_called_once_with('request', stream=False, timeout=expected)


def _product_row(name, size=4):
    return {'obs_collection': 'HST', 'obs_id': name[:9], 'productFilename': name,
            'dataURI': f'mast:HST/product/{name}', 'size': size}


def test_download_files_retries_each_file(tmp_path, monkeypatch):
    # A failure of one file retries that file only
    failures = {'b_raw.fits': [requests.exceptions.ReadTimeout('stalled')]}
    calls = []
    def fake_download_mast_file(uri, local_path, expected_size=None, session=None):
        name = uri.rpartition('/')[2]
        calls.append(name)
        if failures.get(name):
            raise failures[name].pop(0)
        with open(local_path, 'w') as f:
            f.write('data')
    monkeypatch.setattr(query_utils, 'download_mast_file', fake_download_mast_file)
    rows = [_product_row('a_raw.fits'), _product_row('b_raw.fits'),
            _product_row('c_raw.fits')]
    assert query_utils.download_files(rows, str(tmp_path),
                                      filename_fn=query_utils.tmp_download_filename) == 3
    assert calls == ['a_raw.fits', 'b_raw.fits', 'b_raw.fits', 'c_raw.fits']


def test_download_files_resumes_a_failed_visit(tmp_path, monkeypatch):
    # Complete downloads left by a failed attempt are kept; a file that is the wrong
    # size, or whose size MAST does not list, is downloaded again
    base = tmp_path / 'mastDownload' / 'HST'
    for name, text in [('a_raw.fits', 'data'), ('b_raw.fits', 'da'),
                       ('c_raw.fits', 'data')]:
        (base / name[:9]).mkdir(parents=True, exist_ok=True)
        (base / name[:9] / f'tmp_{name}').write_text(text)
    calls = []
    def fake_download_mast_file(uri, local_path, expected_size=None, session=None):
        calls.append(uri.rpartition('/')[2])
        with open(local_path, 'w') as f:
            f.write('data')
    monkeypatch.setattr(query_utils, 'download_mast_file', fake_download_mast_file)
    rows = [_product_row('a_raw.fits'), _product_row('b_raw.fits'),
            _product_row('c_raw.fits', size=None), _product_row('d_raw.fits')]
    assert query_utils.download_files(rows, str(tmp_path),
                                      filename_fn=query_utils.tmp_download_filename) == 3
    assert calls == ['b_raw.fits', 'c_raw.fits', 'd_raw.fits']


class _ListLogger:
    """Records the messages logged at each level."""
    def __init__(self):
        self.messages = []
    def info(self, message, *args):
        self.messages.append(('info', message))
    def warning(self, message, *args):
        self.messages.append(('warning', message))


BLOCK = query_utils.FITS_BLOCK_SIZE


@pytest.mark.parametrize('rejected_sizes,max_retries,filename,expected', [
    ([3 * BLOCK] * 4, 5, 'x_trl.fits', 3 * BLOCK),       # every attempt the same
    ([3 * BLOCK] * 3, 5, 'x_trl.fits', None),            # not yet the last attempt
    ([3 * BLOCK, 3 * BLOCK, 2 * BLOCK, 3 * BLOCK], 5, 'x_trl.fits', None),  # differ
    ([3 * BLOCK + 1] * 4, 5, 'x_trl.fits', None),        # not whole FITS blocks
    ([0] * 4, 5, 'x_trl.fits', None),                    # empty
    ([None] * 4, 5, 'x_trl.fits', None),                 # size unknown
    ([3 * BLOCK] * 4, 5, 'x_raw.jpg', None),             # not a FITS file
    ([], 1, 'x_trl.fits', None),                         # a single attempt
])
def test_unlisted_size_to_accept(rejected_sizes, max_retries, filename, expected):
    assert query_utils.unlisted_size_to_accept(rejected_sizes, max_retries,
                                               filename) == expected


def _download_with_retries(tmp_path, monkeypatch, served_sizes, filename='x_trl.fits',
                           listed=79 * BLOCK):
    """Download a file listed as `listed` bytes from a server that sends served_sizes
    bytes on successive attempts. Return (path, logger)."""
    monkeypatch.setattr(query_utils.time, 'sleep', lambda seconds: None)
    session = _FakeSession(*[_FakeResponse([b'x' * n]) for n in served_sizes])
    path = str(tmp_path / f'tmp_{filename}')
    logger = _ListLogger()
    query_utils.download_mast_file_with_retries(f'mast:HST/product/{filename}', path,
                                                listed, session, logger,
                                                max_retries=len(served_sizes))
    return (path, logger)


def test_download_keeps_a_file_mast_lists_with_another_size(tmp_path, monkeypatch):
    # 13633's icii04ekq_trl.fits was 230400 bytes on every attempt; MAST lists 227520
    (path, logger) = _download_with_retries(tmp_path, monkeypatch, [80 * BLOCK] * 3)
    assert os.path.getsize(path) == 80 * BLOCK
    warnings = [message for (level, message) in logger.messages if level == 'warning']
    assert warnings == ['x_trl.fits is 230400 bytes on all 3 attempts, a whole number '
                        'of FITS blocks; MAST lists 227520; kept']


def test_download_gets_the_listed_size_on_the_last_attempt(tmp_path, monkeypatch):
    (path, logger) = _download_with_retries(tmp_path, monkeypatch,
                                            [80 * BLOCK, 80 * BLOCK, 79 * BLOCK])
    assert os.path.getsize(path) == 79 * BLOCK
    assert not [level for (level, _) in logger.messages if level == 'warning']


@pytest.mark.parametrize('served_sizes,filename', [
    ([80 * BLOCK, 81 * BLOCK, 80 * BLOCK], 'x_trl.fits'),     # sizes differ
    ([80 * BLOCK - 7] * 3, 'x_trl.fits'),                     # truncated
    ([80 * BLOCK] * 3, 'x_raw.jpg'),                          # not a FITS file
])
def test_download_rejects_a_file_of_another_size(tmp_path, monkeypatch, served_sizes,
                                                 filename):
    with pytest.raises(query_utils.IncompleteDownloadError):
        _download_with_retries(tmp_path, monkeypatch, served_sizes, filename)
    assert list(tmp_path.iterdir()) == []


def test_download_files_gives_up_on_a_file(tmp_path, monkeypatch):
    def failing_download(uri, local_path, expected_size=None, session=None):
        raise requests.exceptions.ReadTimeout('stalled')
    monkeypatch.setattr(query_utils, 'download_mast_file', failing_download)
    with pytest.raises(requests.exceptions.ReadTimeout):
        query_utils.download_files([_product_row('a_raw.fits')], str(tmp_path),
                                   max_retries=2)


@pytest.mark.parametrize('size,expected', [(1024, 1024), (None, None), ('12', 12)])
def test_listed_size(size, expected):
    assert query_utils.listed_size({'size': size}) == expected


def test_listed_size_masked_or_missing():
    table = Table({'size': [5, 0]}, masked=True)
    table['size'].mask = [False, True]
    assert query_utils.listed_size(table[0]) == 5
    assert query_utils.listed_size(table[1]) is None
    assert query_utils.listed_size({}) is None


def test_partial_downloads_are_removed_not_renamed(tmp_path):
    base = tmp_path / 'mastDownload' / 'HST' / 'obs1'
    base.mkdir(parents=True)
    (base / 'tmp_a.fits').write_text('done')
    (base / 'tmp_b.fits.part').write_text('half')
    query_utils.rename_tmp_prefixed_downloads(str(tmp_path))
    assert sorted(p.name for p in base.iterdir()) == ['a.fits', 'tmp_b.fits.part']
    assert query_utils.remove_partial_downloads(str(tmp_path)) == 1
    assert sorted(p.name for p in base.iterdir()) == ['a.fits']

