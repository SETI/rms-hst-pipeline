##########################################################################################
# tests/test_finalize_exit_status.py
#
# Tests for the exit status of hst-finalize-bundle, which reports a bundle that fails
# validation.
##########################################################################################

import pdslogger
import pytest

from hst_pipeline.pipeline import pipeline_finalize_hst_bundle as pipeline


@pytest.fixture
def finalize(monkeypatch):
    """Replace finalizing, the logger, and the queue; return the list of tasks removed
    from the queue and a function to set the number of validation errors."""
    removed = []
    result = {'errors': 0}
    monkeypatch.setattr(pipeline, 'setup_logger',
                        lambda args, argv=None: pdslogger.NullLogger())
    monkeypatch.setattr(pipeline, 'close_task_logger', lambda logger: None)
    monkeypatch.setattr(pipeline, 'finalize_hst_bundle',
                        lambda proposal_id, logger: result['errors'])
    monkeypatch.setattr(pipeline, 'remove_a_task',
                        lambda *args: removed.append(args))
    return (removed, lambda errors: result.update(errors=errors))


def test_valid_bundle_exits_normally(finalize):
    (removed, set_errors) = finalize
    set_errors(0)
    pipeline.main(['--proposal-id', '7885', '-q'])
    assert removed == [('07885', '', 'finalize_bundle')]


def test_invalid_bundle_exits_with_status_1(finalize):
    # e.g., 01083, whose labels lacked moving_target_keyword: 333 errors
    (removed, set_errors) = finalize
    set_errors(333)
    with pytest.raises(SystemExit) as excinfo:
        pipeline.main(['--proposal-id', '1083', '-q'])
    assert excinfo.value.code == 1
    # The task is still done; finalizing again would not change the outcome
    assert removed == [('01083', '', 'finalize_bundle')]


def test_finalize_exception_is_raised(finalize, monkeypatch):
    def fail(proposal_id, logger):
        raise RuntimeError('broken')
    monkeypatch.setattr(pipeline, 'finalize_hst_bundle', fail)
    with pytest.raises(RuntimeError, match='broken'):
        pipeline.main(['--proposal-id', '1083', '-q'])
