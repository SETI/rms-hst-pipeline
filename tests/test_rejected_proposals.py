##########################################################################################
# tests/test_rejected_proposals.py
#
# Tests that hst-query-products and hst-retrieve-visit do nothing for a proposal whose
# observations query_mast_slice rejects, e.g., an orbital verification program that
# observed no solar system body.
##########################################################################################

from astropy.table import Table

from hst_pipeline import query_hst_products, retrieve_hst_visit


class _FakeLogger:
    def __init__(self):
        self.messages = []
    def info(self, msg, *args):
        self.messages.append(' '.join([msg] + [str(arg) for arg in args]))


def _no_observations(monkeypatch, module):
    """Make the module's MAST query return an empty table, as it does for a rejected
    proposal. Return a function that fails the test, which also replaces the module's
    requests for products and files."""
    def fail(*args, **kwargs):
        raise AssertionError('a rejected proposal was not skipped')
    monkeypatch.setattr(module, 'query_mast_slice',
                        lambda **kwargs: Table({'obs_id': [], 'proposal_type': []}))
    monkeypatch.setattr(module, 'get_filtered_products', fail)
    monkeypatch.setattr(module, 'download_files', fail)
    return fail


def test_query_hst_products_of_rejected_proposal(monkeypatch):
    fail = _no_observations(monkeypatch, query_hst_products)
    monkeypatch.setattr(query_hst_products, 'create_program_dir', fail)
    logger = _FakeLogger()
    assert query_hst_products.query_hst_products('1478', logger) == ([], [])
    assert 'No observations of 1478 to retrieve' in logger.messages


def test_retrieve_hst_visit_of_rejected_proposal(monkeypatch):
    _no_observations(monkeypatch, retrieve_hst_visit)
    logger = _FakeLogger()
    assert retrieve_hst_visit.retrieve_hst_visit('1478', 'a5', logger) == 0
    assert 'No observations of 1478 to retrieve' in logger.messages
