##########################################################################################
# tests/test_get_program_info.py
#
# Tests related to get_prgroam_info task
##########################################################################################

import pytest
import requests
import shutil
import tempfile
from unittest import mock
from astropy.table import Table
import urllib.error
from socket import timeout

from hst_pipeline.get_program_info import (get_program_info,
                                           is_proposal_file_retrieved,
                                           is_proposal_file_different,
                                           create_program_info_file,
                                           download_mast_proposal_page,
                                           download_proposal_files,
                                           save_mast_observations)

class TestGetProgramInfo:
    def setup_method(self):
        self.download_dir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.download_dir)

    @pytest.mark.parametrize(
        'p_id,expected',
        [
            ('7885', {"07885.pro", "07885.prop"}),
            ('9748', {"09748.apt", "09748.pro"}),
        ],
    )
    def test_get_program_info(self, p_id, expected, monkeypatch):
        monkeypatch.setattr('hst_pipeline.get_program_info.download_proposal_files', lambda pid, ddir, logger: expected)
        res = get_program_info(p_id, self.download_dir)
        assert expected == res

    def test_is_proposal_file_retrieved_success(self, monkeypatch, tmp_path):
        class FakeResp:
            def read(self):
                return b'newdata'
        monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout: FakeResp())
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_different', lambda new, fp: True)
        monkeypatch.setattr('os.path.exists', lambda fp: False)
        m = mock.mock_open()
        monkeypatch.setattr('builtins.open', m)
        result = is_proposal_file_retrieved(12345, 'url', str(tmp_path / 'file.pro'), logger=None)
        assert result is True

    def test_is_proposal_file_retrieved_urlerror(self, monkeypatch):
        monkeypatch.setattr('urllib.request.urlopen', mock.Mock(side_effect=mock.Mock(side_effect=urllib.error.URLError(timeout('timeout')))))
        result = is_proposal_file_retrieved(12345, 'url', 'file.pro', logger=None)
        assert result is False

    def test_is_proposal_file_retrieved_urlerror_other(self, monkeypatch):
        class FakeReason(Exception):
            pass
        monkeypatch.setattr('urllib.request.urlopen', mock.Mock(side_effect=urllib.error.URLError(FakeReason())))
        result = is_proposal_file_retrieved(12345, 'url', 'file.pro', logger=None)
        assert result is False

    def test_is_proposal_file_retrieved_no_diff_creates_program_info(self, monkeypatch, tmp_path):
        class FakeResp:
            def read(self):
                return b'newdata'
        monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout: FakeResp())
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_different', lambda new, fp: False)
        monkeypatch.setattr('os.path.exists', lambda fp: False)
        called = {}
        monkeypatch.setattr('hst_pipeline.get_program_info.create_program_info_file', lambda fp: called.setdefault('called', True))
        result = is_proposal_file_retrieved(12345, 'url', str(tmp_path / 'file.pro'), logger=None)
        assert result is False
        assert called['called']

    def test_is_proposal_file_different_true_false(self, tmp_path):
        file_path = tmp_path / 'file.pro'
        file_path.write_bytes(b'old')
        assert is_proposal_file_different(b'new', str(file_path)) is True
        assert is_proposal_file_different(b'old', str(file_path)) is False
        assert is_proposal_file_different(b'anything', str(tmp_path / 'doesnotexist')) is True

    def test_create_program_info_file(self, monkeypatch, tmp_path):
        file_path = tmp_path / 'file.pro'
        file_path.write_text('dummy')
        class FakeCitation:
            @staticmethod
            def create_from_file(fp):
                class Fake:
                    def write(self, outfp):
                        FakeCitation.called = (fp, outfp)
                return Fake()
        monkeypatch.setattr('hst_pipeline.get_program_info.Citation_Information', FakeCitation)
        monkeypatch.setattr('hst_pipeline.get_program_info.PROGRAM_INFO_FILE', 'program-info.txt')
        create_program_info_file(str(file_path))
        assert hasattr(FakeCitation, 'called')
        assert FakeCitation.called[0] == str(file_path)
        assert FakeCitation.called[1].endswith('program-info.txt')

    def test_download_proposal_files(self, monkeypatch, tmp_path):
        monkeypatch.setattr('hst_pipeline.get_program_info.get_formatted_proposal_id', lambda pid: '12345')
        monkeypatch.setattr('hst_pipeline.get_program_info.DOCUMENT_EXT', ('pro', 'apt'))
        monkeypatch.setattr('hst_pipeline.get_program_info.DOCUMENT_EXT_FOR_CITATION_INFO', ('pro',))
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_retrieved', lambda pid, url, fp, logger=None, now=None: True)
        monkeypatch.setattr('hst_pipeline.get_program_info.create_program_info_file', lambda fp: None)
        logger = mock.Mock()
        logger.open = mock.Mock()
        logger.info = mock.Mock()
        res = download_proposal_files(12345, str(tmp_path), logger=logger)
        assert res == {'12345.pro', '12345.apt'}

    def test_download_proposal_files_falls_back_to_mast(self, monkeypatch, tmp_path):
        # No .apt or .pro file at STScI: the MAST proposal page is fetched instead
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_retrieved',
                            lambda pid, url, fp, logger=None, now=None: False)
        called = []
        monkeypatch.setattr('hst_pipeline.get_program_info.download_mast_proposal_page',
                            lambda pid, d, logger=None, now=None: called.append(pid) or
                            '01086.html')
        res = download_proposal_files(1086, str(tmp_path), logger=mock.Mock())
        assert called == [1086]
        assert res == {'01086.html'}

    def test_download_proposal_files_no_fallback_with_pro(self, monkeypatch, tmp_path):
        # An existing, unchanged .pro file means the MAST page is not needed
        (tmp_path / '05825.pro').write_text('pro')
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_retrieved',
                            lambda pid, url, fp, logger=None, now=None: False)
        monkeypatch.setattr('hst_pipeline.get_program_info.download_mast_proposal_page',
                            mock.Mock(side_effect=AssertionError('not expected')))
        assert download_proposal_files(5825, str(tmp_path), logger=mock.Mock()) == set()

    def test_download_mast_proposal_page(self, monkeypatch, tmp_path):
        urls = []
        def fake_retrieved(pid, url, fp, logger=None, now=None):
            urls.append(url)
            with open(fp, 'w') as f:
                f.write('page')
            return True
        created = []
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_retrieved',
                            fake_retrieved)
        monkeypatch.setattr('hst_pipeline.get_program_info.create_program_info_file',
                            created.append)
        res = download_mast_proposal_page('01086', str(tmp_path), logger=mock.Mock())
        assert res == '01086.html'
        assert urls == ['https://archive.stsci.edu/proposal_search.php?id=1086&mission=hst']
        assert created == [str(tmp_path / '01086.html')]

    def test_download_mast_proposal_page_unreadable(self, monkeypatch, tmp_path):
        # A page without proposal info is not kept; MAST's observation records are used
        # instead
        def fake_retrieved(pid, url, fp, logger=None, now=None):
            with open(fp, 'w') as f:
                f.write('No proposal found')
            return True
        def fake_create(fp):
            raise ValueError('missing title')
        saved = []
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_retrieved',
                            fake_retrieved)
        monkeypatch.setattr('hst_pipeline.get_program_info.create_program_info_file',
                            fake_create)
        monkeypatch.setattr('hst_pipeline.get_program_info.save_mast_observations',
                            lambda pid, ddir, logger: saved.append(pid) or 'summary')
        logger = mock.Mock()
        assert download_mast_proposal_page(4113, str(tmp_path), logger=logger) == 'summary'
        assert saved == [4113]
        assert not (tmp_path / '04113.html').exists()
        assert any('missing title' in call[0][0] for call in logger.info.call_args_list)
        logger.error.assert_not_called()

    def test_save_mast_observations(self, monkeypatch, tmp_path):
        table = Table({'proposal_id': ['4113'], 'proposal_type': ['GTO/OS'],
                       'proposal_pi': ['Caldwell, John J.'],
                       'obs_title': ['AURORAL IMAGING OF JUPITER WITH THE FOC CYCLE 2'],
                       't_max': [49178.1]})
        monkeypatch.setattr('hst_pipeline.get_program_info.query_program_observations',
                            lambda pid, logger: table)
        logger = mock.Mock()
        assert save_mast_observations(4113, str(tmp_path), logger) == \
            '04113-mast-observations.json'
        assert (tmp_path / '04113-mast-observations.json').exists()
        lines = (tmp_path / 'program-info.txt').read_text().splitlines()
        assert lines[1:4] == ['4113', 'GTO/OS', 'John J. Caldwell']
        logger.error.assert_not_called()

    @pytest.mark.parametrize('error', [
        requests.exceptions.ReadTimeout('stalled'),    # every retry failed
        ValueError('MAST has no observation records'),
    ])
    def test_save_mast_observations_fails(self, monkeypatch, tmp_path, error):
        def fail(pid, logger):
            raise error
        monkeypatch.setattr('hst_pipeline.get_program_info.query_program_observations',
                            fail)
        logger = mock.Mock()
        assert save_mast_observations(99999, str(tmp_path), logger) is None
        assert list(tmp_path.iterdir()) == []
        assert str(error) in logger.error.call_args[0][0]

    def test_save_mast_observations_unknown_cycle(self, monkeypatch, tmp_path):
        # The summary is not kept if no citation can be made from it
        table = Table({'proposal_id': ['5000'], 'proposal_type': ['GO'],
                       'proposal_pi': ['Doe, Jane'], 'obs_title': ['COMET'],
                       't_max': [49500.0]})
        monkeypatch.setattr('hst_pipeline.get_program_info.query_program_observations',
                            lambda pid, logger: table)
        logger = mock.Mock()
        assert save_mast_observations(5000, str(tmp_path), logger) is None
        assert list(tmp_path.iterdir()) == []
        assert 'cannot tell the cycle' in logger.error.call_args[0][0]
