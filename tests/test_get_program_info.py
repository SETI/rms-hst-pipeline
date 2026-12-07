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

from hst_pipeline.citations import Citation_Information
from hst_pipeline.get_program_info import (ProposalPageError,
                                           get_program_info,
                                           is_proposal_file_retrieved,
                                           is_proposal_file_different,
                                           download_mast_proposal_page,
                                           download_proposal_files,
                                           mast_page_kind,
                                           proposal_file_problem,
                                           save_mast_observations)

MAST_URL_1086 = 'https://archive.stsci.edu/proposal_search.php?id=1086&mission=hst'

# The parts of MAST's proposal search pages that matter: one with proposal information,
# the one MAST returns for a proposal it has no information about, and the error page it
# sometimes returns, with HTTP status 200, in place of either.
MAST_PAGE = (b"<html><body><h2 align='center'>RING PARTICLES<br> HST Proposal 1086</h2>"
             b"<center><H3>Robert Bless <span>(ADS)</span></H3></center>"
             b"<b>Cycle: </b>2<br> <B>Proposal type:</B>   GTO/HSP<br>"
             b"<HR><H2>Proposal Abstract</H2> <p>Rings.</p></body></html>")
MAST_EMPTY_PAGE = b"<html><body><h2 align='center'></h2></body></html>"
MAST_ERROR_PAGE = b"<html><body>Can't connect to MASTOPSDB1</body></html>"

def fake_mast(monkeypatch, *pages):
    """Make the MAST proposal page downloads return these pages in turn, and skip the
    waits between retries. Returns the list of URLs requested."""
    pages = list(pages)
    urls = []
    def fetch(pid, url, logger=None):
        urls.append(url)
        return pages.pop(0) if len(pages) > 1 else pages[0]
    monkeypatch.setattr('hst_pipeline.get_program_info.fetch_proposal_file', fetch)
    monkeypatch.setattr('hst_pipeline.get_program_info.time.sleep', lambda s: None)
    return urls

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

    def test_is_proposal_file_retrieved_unchanged(self, monkeypatch, tmp_path):
        # An unchanged file is neither rewritten nor reported as retrieved
        class FakeResp:
            def read(self):
                return b'olddata'
        file_path = tmp_path / 'file.pro'
        file_path.write_bytes(b'olddata')
        monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout: FakeResp())
        result = is_proposal_file_retrieved(12345, 'url', str(file_path), logger=None)
        assert result is False
        assert sorted(p.name for p in tmp_path.iterdir()) == ['file.pro']

    def test_is_proposal_file_different_true_false(self, tmp_path):
        file_path = tmp_path / 'file.pro'
        file_path.write_bytes(b'old')
        assert is_proposal_file_different(b'new', str(file_path)) is True
        assert is_proposal_file_different(b'old', str(file_path)) is False
        assert is_proposal_file_different(b'anything', str(tmp_path / 'doesnotexist')) is True

    def test_download_proposal_files(self, monkeypatch, tmp_path):
        monkeypatch.setattr('hst_pipeline.get_program_info.get_formatted_proposal_id', lambda pid: '12345')
        monkeypatch.setattr('hst_pipeline.get_program_info.DOCUMENT_EXT', ('pro', 'apt'))
        monkeypatch.setattr('hst_pipeline.get_program_info.DOCUMENT_EXT_FOR_CITATION_INFO', ('pro',))
        def fake_retrieved(pid, url, fp, logger=None, now=None):
            with open(fp, 'w') as f:
                f.write('proposal')
            return True
        monkeypatch.setattr('hst_pipeline.get_program_info.is_proposal_file_retrieved', fake_retrieved)
        monkeypatch.setattr('hst_pipeline.get_program_info.download_mast_proposal_page',
                            mock.Mock(side_effect=AssertionError('not expected')))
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
        urls = fake_mast(monkeypatch, MAST_PAGE)
        res = download_mast_proposal_page('01086', str(tmp_path), logger=mock.Mock())
        assert res == '01086.html'
        assert urls == [MAST_URL_1086]
        assert (tmp_path / '01086.html').read_bytes() == MAST_PAGE
        # The page is kept, and nothing else is written beside it
        assert sorted(p.name for p in tmp_path.iterdir()) == ['01086.html']

    def test_download_mast_proposal_page_unchanged(self, monkeypatch, tmp_path):
        (tmp_path / '01086.html').write_bytes(MAST_PAGE)
        fake_mast(monkeypatch, MAST_PAGE)
        assert download_mast_proposal_page(1086, str(tmp_path), logger=mock.Mock()) is None
        assert sorted(p.name for p in tmp_path.iterdir()) == ['01086.html']

    def test_download_mast_proposal_page_empty(self, monkeypatch, tmp_path):
        # MAST has no information about the proposal; its observation records are used
        fake_mast(monkeypatch, MAST_EMPTY_PAGE)
        saved = []
        monkeypatch.setattr('hst_pipeline.get_program_info.save_mast_observations',
                            lambda pid, ddir, logger: saved.append(pid) or 'summary')
        logger = mock.Mock()
        assert download_mast_proposal_page(4113, str(tmp_path), logger=logger) == 'summary'
        assert saved == [4113]
        assert list(tmp_path.iterdir()) == []
        assert any('missing title' in call[0][0] for call in logger.info.call_args_list)
        logger.error.assert_not_called()
        logger.warn.assert_not_called()

    def test_download_mast_proposal_page_error_retried(self, monkeypatch, tmp_path):
        # An error page is retried, and is never saved or treated as an empty page
        urls = fake_mast(monkeypatch, MAST_ERROR_PAGE, MAST_ERROR_PAGE, MAST_PAGE)
        monkeypatch.setattr('hst_pipeline.get_program_info.save_mast_observations',
                            mock.Mock(side_effect=AssertionError('not expected')))
        res = download_mast_proposal_page(1086, str(tmp_path), logger=mock.Mock())
        assert res == '01086.html'
        assert len(urls) == 3
        assert (tmp_path / '01086.html').read_bytes() == MAST_PAGE

    @pytest.mark.parametrize('page', [MAST_ERROR_PAGE, MAST_EMPTY_PAGE, None])
    def test_download_mast_proposal_page_keeps_saved_page(self, monkeypatch, tmp_path,
                                                          page):
        # A saved page is neither replaced nor backed up, so the document's version is
        # unchanged, when MAST returns error pages, an empty page, or nothing
        (tmp_path / '01086.html').write_bytes(MAST_PAGE)
        fake_mast(monkeypatch, page)
        monkeypatch.setattr('hst_pipeline.get_program_info.save_mast_observations',
                            mock.Mock(side_effect=AssertionError('not expected')))
        logger = mock.Mock()
        assert download_mast_proposal_page(1086, str(tmp_path), logger=logger) is None
        assert sorted(p.name for p in tmp_path.iterdir()) == ['01086.html']
        assert (tmp_path / '01086.html').read_bytes() == MAST_PAGE
        assert 'Keeping the saved 01086.html' in logger.warn.call_args[0][0]

    def test_download_mast_proposal_page_error_no_saved_page(self, monkeypatch, tmp_path):
        # With no saved page, persistent error pages fail the task rather than fall back
        # to MAST's observation records
        urls = fake_mast(monkeypatch, MAST_ERROR_PAGE)
        monkeypatch.setattr('hst_pipeline.get_program_info.save_mast_observations',
                            mock.Mock(side_effect=AssertionError('not expected')))
        with pytest.raises(ProposalPageError, match='only error pages'):
            download_mast_proposal_page(1086, str(tmp_path), logger=mock.Mock())
        assert len(urls) == 5
        assert list(tmp_path.iterdir()) == []

    def test_download_mast_proposal_page_changed(self, monkeypatch, tmp_path):
        # A changed page with citation info replaces the saved one, which is backed up
        (tmp_path / '01086.html').write_bytes(MAST_PAGE.replace(b'Rings.', b'Old.'))
        fake_mast(monkeypatch, MAST_PAGE)
        backups = []
        monkeypatch.setattr('hst_pipeline.get_program_info.backup_file',
                            lambda pid, visit, fp, now=None: backups.append(fp))
        assert download_mast_proposal_page(1086, str(tmp_path), logger=mock.Mock()) == \
            '01086.html'
        assert backups == [str(tmp_path / '01086.html')]
        assert (tmp_path / '01086.html').read_bytes() == MAST_PAGE

    @pytest.mark.parametrize('contents,expected', [
        (MAST_PAGE, 'citation'),
        (MAST_EMPTY_PAGE, 'empty'),
        (MAST_ERROR_PAGE, 'error'),
        (None, 'error'),
    ])
    def test_mast_page_kind(self, contents, expected):
        assert mast_page_kind(contents)[0] == expected

    @pytest.mark.parametrize('contents,name,problem', [
        (b'%PDF-1.5 ...', '07885.pdf', None),
        (b'<!DOCTYPE html><html>Down for maintenance</html>', '07885.pdf', 'not a PDF'),
        (b'<?xml version="1.0"?><HSTProposal/>', '09748.apt', None),
        (b'   7885(  4) - text', '07885.pro', None),
        (b'\n<!DOCTYPE HTML PUBLIC "-//IETF//DTD HTML 2.0//EN">', '07885.pro', 'HTML'),
        (b'<html><body>Error</body></html>', '09748.apt', 'HTML'),
        (b' \n', '07885.prop', 'empty'),
    ])
    def test_proposal_file_problem(self, contents, name, problem):
        result = proposal_file_problem(contents, name)
        if problem is None:
            assert result is None
        else:
            assert problem in result

    def test_is_proposal_file_retrieved_ignores_bad_download(self, monkeypatch,
                                                             tmp_path):
        # An HTML error page in place of a proposal file neither replaces nor backs up
        # the saved file
        filepath = tmp_path / '07885.pro'
        filepath.write_bytes(b'7885 proposal')
        class FakeResp:
            def read(self):
                return b'<html><body>Service unavailable</body></html>'
        monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout: FakeResp())
        monkeypatch.setattr('hst_pipeline.get_program_info.backup_file',
                            mock.Mock(side_effect=AssertionError('not expected')))
        logger = mock.Mock()
        assert not is_proposal_file_retrieved(7885, 'url', str(filepath), logger=logger)
        assert filepath.read_bytes() == b'7885 proposal'
        assert 'it is an HTML page' in logger.warn.call_args[0][0]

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
        summary = tmp_path / '04113-mast-observations.json'
        assert summary.exists()
        assert not (tmp_path / 'program-info.txt').exists()
        info = Citation_Information.create_from_file(str(summary))
        assert (info.propno, info.category) == (4113, 'GTO/OS')
        assert info.authors == ['John J. Caldwell']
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
