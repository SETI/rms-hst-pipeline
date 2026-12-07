##########################################################################################
# get_program_info.py
#
# get_program_info is the main function called in get_program_info pipeline task script.
# It will do these actions:
#
# - Download the proposal files via a web query.
# - Ignore a download that isn't the file it should be (an HTML error page in place of a
#   .pro file, say), keeping the existing file.
# - If these files are the same as the existing ones, return.
# - Otherwise:
#   - Rename each existing file by appending “-<ymdhms>” before its extension and moving
#     it to a backups/ subdirectory.
#   - Save the newly downloaded files.
# - If there is no .apt or .pro file (as for early programs), fall back to the MAST
#   proposal search page for the citation info, or, if that page is empty, to MAST's
#   observation records. MAST sometimes returns an error page instead ("Can't connect to
#   MASTOPSDB1"), with HTTP status 200; it is retried, and it never replaces a saved
#   page.
#
# Each backup counts as a revision of the bundle's document collection
# (finalize_document.count_document_revisions), so a file is replaced only by a valid
# download whose bytes differ.
#
# The citation itself is read from these files when the bundle is finalized
# (general_utils.get_citation_info).
##########################################################################################

import os
import pdslogger
from socket import timeout
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from hst_pipeline.citations import Citation_Information
from hst_pipeline.citations.citation_information_from_mast import (
    summarize_observations,
    write_observation_summary,
)
from hst_pipeline.hst_helper import (DOCUMENT_EXT,
                                     DOCUMENT_EXT_FOR_CITATION_INFO,
                                     MAST_OBSERVATIONS_SUFFIX,
                                     MAST_PROPOSAL_SUFFIX,
                                     MAST_PROPOSAL_URL)
from hst_pipeline.hst_helper.fs_utils import (backup_file,
                                              backup_time,
                                              get_formatted_proposal_id,
                                              get_program_dir_path)
from hst_pipeline.hst_helper.query_utils import (RETRY,
                                                 RETRY_WAITS,
                                                 RETRYABLE_ERRORS,
                                                 query_program_observations)

# MAST's proposal search page for an ID it has no information about has an empty title
# heading. A page with neither this nor citation info is an error page.
MAST_EMPTY_PAGE_MARKER = b"<h2 align='center'></h2>"

class ProposalPageError(Exception):
    """MAST returned only error pages for a program's proposal search page, and there is
    no saved copy of the page to fall back on."""
    pass

def get_program_info(proposal_id, download_dir=None, logger=None):
    """Download the proposal files for the given proposal ID.

    Input:
        proposal_id    a proposal id.

    Returns:    a set of the basenames of the files successfully downloaded.
    """
    logger = logger or pdslogger.EasyLogger()

    download_dir = download_dir or get_program_dir_path(proposal_id)
    # remove the leading zero's of proposal_id if there is one. The proposal file name
    # does not have the leading zero.
    proposal_id = int(proposal_id)
    logger.info(f'Download proposal files for {proposal_id}')
    res = download_proposal_files(proposal_id, download_dir, logger)
    return res

def is_proposal_file_retrieved(proposal_id, url, filepath, logger=None, now=None):
    """Return a boolean flag to determine if a proposal file is retrieved.

    A download that isn't the file it should be (see proposal_file_problem) is ignored,
    keeping the existing file.

    Input:
        proposal_id    a proposal id.
        url            the url to retrieve the text of a proposal file
        filepath       the file path of the existing proposal file or the file path used
                       to store the newly retrieved proposal file.
        now            the time to append to a replaced file in backups/, shared by the
                       files of one download (see finalize_document's document version);
                       None for the current time.

    Returns:    a boolean that indicates if a proposal file is retrieved.
    """
    logger = logger or pdslogger.EasyLogger()

    new_contents = fetch_proposal_file(proposal_id, url, logger)
    if new_contents is None:
        return False

    problem = proposal_file_problem(new_contents, filepath)
    if problem:
        logger.warn(f'Ignoring {os.path.basename(filepath)} from {url}: {problem}')
        return False

    return save_proposal_file(proposal_id, new_contents, filepath, now=now)

def fetch_proposal_file(proposal_id, url, logger=None):
    """Return the contents of a proposal file or page, or None if it can't be retrieved.

    Input:
        proposal_id    a proposal id.
        url            the url of the file.
        logger         pdslogger to use; None for default EasyLogger.

    Returns:    the contents as bytes, or None.
    """
    logger = logger or pdslogger.EasyLogger()
    try:
        # bandit B310: url is always one of the https STScI or MAST URLs built above.
        resp = urllib.request.urlopen(url, timeout=600)  # nosec B310
        return resp.read()
    except urllib.error.URLError as e:
        if isinstance(e.reason, timeout):
            logger.error(f'Timeout Error. \nURL: {url}')
        else:
            logger.info(f'file from {url} is not found for {proposal_id}')
        return None

def proposal_file_problem(contents, filepath):
    """Return why downloaded contents can't be the proposal file they should be, or None
    if they can. A .pdf must start with "%PDF"; the .apt (XML), .pro, and .prop files
    are text, which an HTML page in their place isn't.

    Input:
        contents    the downloaded contents.
        filepath    the path where the file would be saved, whose extension says what
                    the file is.

    Returns:    a short description of the problem, or None.
    """
    if not contents.strip():
        return 'it is empty'
    if filepath.lower().endswith('.pdf'):
        if not contents.startswith(b'%PDF'):
            return 'it is not a PDF'
        return None
    head = contents.lstrip()[:200].lower()
    if head.startswith((b'<!doctype html', b'<html', b'<head', b'<body')):
        return 'it is an HTML page'
    return None

def save_proposal_file(proposal_id, contents, filepath, now=None):
    """Save the contents of a proposal file if they differ from the existing file, moving
    the existing file to backups/.

    Input:
        proposal_id    a proposal id.
        contents       the new contents.
        filepath       the path of the file.
        now            the time to append to a replaced file in backups/; None for the
                       current time.

    Returns:    True if the file was saved; False if it was unchanged.
    """
    if not is_proposal_file_different(contents, filepath):
        return False
    # Back up the current proposal file if there is a different one
    if os.path.exists(filepath):
        backup_file(proposal_id, None, filepath, now=now)
    # Save the new proposal file
    with open(filepath, 'wb') as f:
        f.write(contents)
    return True

def is_proposal_file_different(new_contents, filepath):
    """Return a boolean flag to determine if a proposal file needs to be replaced/created.

    Input:
        contents    the contents of the newly retrieved proposal file.
        filepath    the file path of the existing proposal file or the file path used to
                    store the newly retrieved proposal file.

    Returns:    a boolean that indicates if a proposal file needs to be replaced/created.
    """
    if os.path.exists(filepath):
        with open(filepath, 'rb') as f:
            file_contents = f.read()
        return file_contents != new_contents
    else:
        return True

def download_proposal_files(proposal_id, download_dir, logger=None):
    """Download proposal files for the given proposal ID into a directory and return a
    set of the basenames of the files successfully downloaded.

    Input:
        proposal_id     a proposal id.
        download_dir    the directory to store proposal files.

    Returns:    a set of the basenames of the files successfully downloaded.
    """
    logger = logger or pdslogger.EasyLogger()
    formatted_proposal_id = get_formatted_proposal_id(proposal_id)
    # A table contains a list of tuple (url for a proposal file, stored file name)
    table = [
        (f'https://www.stsci.edu/hst/phase2-public/{proposal_id}.{suffix}',
         f'{formatted_proposal_id}.{suffix}') for suffix in DOCUMENT_EXT
    ]

    res = set()
    now = backup_time()     # one time for every file this download replaces
    logger.open('Download proposal files')
    for (url, basename) in table:
        filepath = os.path.join(download_dir, basename)
        # Download the new proposal files if necessary
        if is_proposal_file_retrieved(proposal_id, url, filepath, logger=logger,
                                      now=now):
            logger.info(f'Retrieve {basename} from {url}')
            res.add(basename)

    # Early programs have no .apt or .pro file; use the MAST proposal search page instead
    has_citation_file = any(os.path.exists(os.path.join(download_dir, basename))
                            for (_, basename) in table
                            if basename.rpartition('.')[2]
                            in DOCUMENT_EXT_FOR_CITATION_INFO)
    if not has_citation_file:
        basename = download_mast_proposal_page(proposal_id, download_dir, logger,
                                               now=now)
        if basename:
            res.add(basename)

    return res

def download_mast_proposal_page(proposal_id, download_dir, logger=None, now=None):
    """Download the MAST proposal search page of a program, the fallback for programs
    with no .apt or .pro file, and keep it only if its citation info can be read.

    MAST sometimes returns an error page in place of the proposal search page, with HTTP
    status 200. Such a page is retried (RETRY times, waiting RETRY_WAITS), and neither it
    nor an empty page ever replaces a saved page with citation info: that would count as
    a revision of the document (finalize_document.count_document_revisions). Only when
    there is no saved page and MAST's page is empty, meaning MAST has no information
    about the proposal, does the citation come from MAST's observation records.

    Input:
        proposal_id     a proposal id.
        download_dir    the directory to store the page.
        logger          pdslogger to use; None for default EasyLogger.
        now             the time to append to a replaced page in backups/; None for the
                        current time.

    Returns:    the basename of the page if it was newly downloaded or changed and
                its citation info could be read, or of the observation summary if that
                was used instead; otherwise None.

    Raises:     ProposalPageError if MAST returns only error pages and there is no
                saved page.
    """
    logger = logger or pdslogger.EasyLogger()
    formatted_proposal_id = get_formatted_proposal_id(proposal_id)
    url = MAST_PROPOSAL_URL.format(int(proposal_id))
    basename = f'{formatted_proposal_id}{MAST_PROPOSAL_SUFFIX}'
    filepath = os.path.join(download_dir, basename)
    has_saved_page = os.path.exists(filepath)

    logger.info(f'No .apt or .pro file for {proposal_id}; using {url}')
    for attempt in range(1, RETRY + 1):
        contents = fetch_proposal_file(proposal_id, url, logger)
        (kind, reason) = mast_page_kind(contents)
        if kind != 'error':
            break
        if attempt < RETRY:
            wait = RETRY_WAITS[min(attempt, len(RETRY_WAITS)) - 1]
            logger.info(f'MAST proposal page for {proposal_id} is an error page '
                        f'({reason}); retry #{attempt} of {RETRY - 1} in {wait} s')
            time.sleep(wait)

    if kind == 'citation':
        if save_proposal_file(proposal_id, contents, filepath, now=now):
            return basename
        return None

    if has_saved_page:
        logger.warn(f'Keeping the saved {basename}: MAST returned '
                    + ('a page with no proposal information' if kind == 'empty'
                       else f'only error pages ({reason})') + f' from {url}')
        return None

    if kind == 'error':
        raise ProposalPageError(f'MAST returned only error pages for {proposal_id} '
                                f'({reason}) from {url}')

    # The page has no proposal information, e.g., MAST has no such proposal
    logger.info(f'No citation info for {proposal_id} in {url}: {reason}')
    return save_mast_observations(proposal_id, download_dir, logger)

def mast_page_kind(contents):
    """Classify the contents of a downloaded MAST proposal search page.

    Input:
        contents    the page as bytes, or None if it could not be retrieved.

    Returns:    a tuple (kind, reason): kind is 'citation' if citation info can be read
                from the page, 'empty' if it is MAST's page for a proposal it has no
                information about, or 'error' otherwise; reason says why the page has no
                citation info, or is None.
    """
    if contents is None:
        return ('error', 'not retrieved')

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, 'page' + MAST_PROPOSAL_SUFFIX)
        with open(path, 'wb') as f:
            f.write(contents)
        try:
            Citation_Information.create_from_file(path)
            return ('citation', None)
        except ValueError as e:
            reason = str(e).replace(' in ' + path, '')

    if MAST_EMPTY_PAGE_MARKER in contents:
        return ('empty', reason)
    return ('error', reason)

def save_mast_observations(proposal_id, download_dir, logger=None):
    """Save a summary of MAST's observation records of a program and check that a
    citation can be read from it; the fallback for programs whose MAST proposal search
    page is empty. The summary stays in the pipeline directory and is not delivered.

    Input:
        proposal_id     a proposal id.
        download_dir    the directory to store the summary.
        logger          pdslogger to use; None for default EasyLogger.

    Returns:    the basename of the summary if its citation info could be read;
                otherwise None.
    """
    logger = logger or pdslogger.EasyLogger()
    formatted_proposal_id = get_formatted_proposal_id(proposal_id)
    basename = f'{formatted_proposal_id}{MAST_OBSERVATIONS_SUFFIX}'
    filepath = os.path.join(download_dir, basename)

    logger.info(f'Using MAST observation records for the citation info of {proposal_id}')
    try:
        table = query_program_observations(proposal_id, logger)
        write_observation_summary(summarize_observations(table), filepath)
        # Raises ValueError if the summary has no citation info
        Citation_Information.create_from_file(filepath)
    except (ValueError,) + RETRYABLE_ERRORS as e:
        logger.error(f'No citation info for {proposal_id} in MAST observation records: '
                     f'{e}')
        if os.path.exists(filepath):
            os.remove(filepath)
        return None

    return basename
