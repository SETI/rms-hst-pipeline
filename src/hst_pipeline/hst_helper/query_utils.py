##########################################################################################
# hst_helper/query_utils.py
#
# This file contains helper functions related to MAST query, including querying MAST,
# getting file suffix & instrument ids from the table row, downloading files, and etc.
##########################################################################################

import julian
import numpy
import os
import pdslogger
import re
import requests
import requests.adapters
import time
from collections import defaultdict
from urllib.parse import quote

from astroquery.exceptions import RemoteServiceError
from astroquery.mast import Observations
from astroquery.mast import conf as mast_conf
from . import (BROWSE_PROD_EXT,
               DOWNLOAD_TMP_PREFIX,
               END_DATE,
               PARTIAL_DOWNLOAD_SUFFIX,
               RETRY,
               START_DATE)
from .fs_utils import (get_formatted_proposal_id,
                       get_format_term,
                       get_visit)
from hst_pipeline.product_labels.suffix_info import (ACCEPTED_SUFFIXES,
                                                     ACCEPTED_LETTER_CODES,
                                                     INSTRUMENT_FROM_LETTER_CODE,
                                                     is_accepted_browse_suffix)

def ymd_tuple_to_mjd(ymd):
    """Return Modified Julian Date.

    Input:
        ymd    a tuple of year, month, and day.

    Returns:    Modified Julian Date for a specified day number.
    """
    y, m, d = ymd
    days = julian.day_from_ymd(y, m, d)
    return julian.mjd_from_day(days)

##########################################################################################
# Retrying requests to MAST
##########################################################################################

class IncompleteDownloadError(IOError):
    """A downloaded file is not the size that MAST lists for it.

    Attributes:
        size    the size in bytes of the file that was downloaded, or None.
    """
    def __init__(self, message, size=None):
        super().__init__(message)
        self.size = size

# Seconds to wait before each successive retry of a failed request; the last is repeated.
RETRY_WAITS = (10, 30, 60, 120, 240)

# Errors that a later attempt may not repeat: timeouts, refused or dropped connections,
# server errors, and truncated downloads. astroquery and requests raise their own classes,
# not the built-in ConnectionError and TimeoutError.
RETRYABLE_ERRORS = (requests.exceptions.RequestException,
                    RemoteServiceError,
                    IncompleteDownloadError,
                    ConnectionError,
                    TimeoutError)

# HTTP status codes below 500 that are worth retrying: request timeout, too many requests
RETRYABLE_HTTP_CLIENT_ERRORS = {408, 429}

def is_retryable(error):
    """True if a failed request may succeed when retried. An HTTP client error, such as
    404 Not Found, will not, except for those in RETRYABLE_HTTP_CLIENT_ERRORS.

    Input:
        error    the exception raised by the request.

    Returns:    True if the request should be retried.
    """
    if not isinstance(error, RETRYABLE_ERRORS):
        return False
    response = getattr(error, 'response', None)
    status = getattr(response, 'status_code', None)
    if isinstance(error, requests.exceptions.HTTPError) and status is not None:
        return status >= 500 or status in RETRYABLE_HTTP_CLIENT_ERRORS
    return True

def with_retries(func, description, logger=None, max_retries=RETRY):
    """Call func(), retrying it after a wait (RETRY_WAITS) when it raises an error that a
    later attempt may not repeat (see is_retryable).

    Input:
        func           the function to call, with no arguments.
        description    what func does, for the log, e.g., "MAST query".
        logger         pdslogger to use; None for default EasyLogger.
        max_retries    the number of attempts before giving up.

    Returns:    the value returned by func().

    Raises:     the last error, if every attempt fails or the error is not retryable.
    """
    logger = logger or pdslogger.EasyLogger()
    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except RETRYABLE_ERRORS as error:
            if attempt >= max_retries or not is_retryable(error):
                raise
            wait = RETRY_WAITS[min(attempt, len(RETRY_WAITS)) - 1]
            logger.info(f'{description} failed ({type(error).__name__}: {error}); '
                        f'retry #{attempt} of {max_retries - 1} in {wait} s')
            time.sleep(wait)

##########################################################################################
# Timing out MAST queries
##########################################################################################

# (connect, read) timeouts in seconds for each request that astroquery sends to MAST for a
# query or product list: give up on a server that does not accept the connection within a
# minute, or that sends nothing for five minutes. astroquery passes no timeout of its own,
# so a connection that goes silent would otherwise wait forever; its conf.timeout is
# checked only between polls of a query that MAST reports is still executing.
QUERY_TIMEOUT = (60, 300)

class TimeoutHTTPAdapter(requests.adapters.HTTPAdapter):
    """An HTTPAdapter that sends a request made without a timeout with its own instead.

    Attributes:
        timeout    the timeout given to such a request, in seconds: a number or a
                   (connect, read) tuple.
    """
    def __init__(self, timeout, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timeout = timeout

    def send(self, request, stream=False, timeout=None, **kwargs):
        """Send the request, with this adapter's timeout if it has none."""
        if timeout is None:
            timeout = self.timeout
        return super().send(request, stream=stream, timeout=timeout, **kwargs)

def set_query_timeout(session, timeout=None):
    """Make every request sent through session without a timeout use one, so that a
    stalled request raises requests.exceptions.Timeout (which with_retries retries).

    Input:
        session    the requests.Session.
        timeout    the timeout, in seconds: a number or a (connect, read) tuple; None for
                   QUERY_TIMEOUT.
    """
    adapter = TimeoutHTTPAdapter(QUERY_TIMEOUT if timeout is None else timeout)
    session.mount('https://', adapter)
    session.mount('http://', adapter)

# astroquery's MAST queries and product lists all go through this one session
set_query_timeout(Observations._session)

##########################################################################################
# Downloading files from MAST
##########################################################################################

# The MAST download service; astroquery's Observations.download_file uses the same one
MAST_DOWNLOAD_URL = mast_conf.server + '/api/v0.1/Download/file'

# (connect, read) timeouts in seconds for each download: give up on a server that does not
# accept the connection within a minute, or that sends nothing for five minutes.
DOWNLOAD_TIMEOUT = (60, 300)

# Bytes read at a time while downloading
DOWNLOAD_CHUNK_SIZE = 1 << 20

def download_mast_file(uri, local_path, expected_size=None, session=None,
                       accepted_size=None):
    """Download one file from MAST, with timeouts, so that a stalled transfer raises an
    error instead of waiting forever. The file is written as local_path +
    PARTIAL_DOWNLOAD_SUFFIX and renamed to local_path once it is complete.

    Input:
        uri              the file's MAST data URI, e.g.,
                         "mast:HST/product/u3es1001t_c0m.fits".
        local_path       the path to write.
        expected_size    the file size in bytes that MAST lists, or None if unknown.
        session          requests.Session to use; None for a new connection.
        accepted_size    another size in bytes to accept, or None; see
                         unlisted_size_to_accept.

    Returns:    the size in bytes of the file written.

    Raises:     requests.exceptions.RequestException for a failed request, or
                IncompleteDownloadError if the file is neither expected_size nor
                accepted_size bytes long.
    """
    url = MAST_DOWNLOAD_URL + '?uri=' + quote(uri, safe=':/')
    partial_path = local_path + PARTIAL_DOWNLOAD_SUFFIX
    getter = session.get if session else requests.get
    try:
        with getter(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
            response.raise_for_status()
            with open(partial_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    f.write(chunk)

        size = os.path.getsize(partial_path)
        if expected_size is not None and size not in (expected_size, accepted_size):
            raise IncompleteDownloadError(f'{os.path.basename(local_path)} is {size} '
                                          f'bytes; MAST lists {expected_size}', size)
        os.replace(partial_path, local_path)
    finally:
        if os.path.exists(partial_path):
            os.remove(partial_path)

    return size

# Every FITS file is a whole number of these blocks, in bytes
FITS_BLOCK_SIZE = 2880

def unlisted_size_to_accept(rejected_sizes, max_retries, filename):
    """The size to accept, other than the one MAST lists, on the last attempt at a
    download whose earlier attempts were all rejected for not being the listed size.

    MAST sometimes lists a size for a file that differs from the file it serves; e.g.,
    in 13609 and 13633, a trl file one FITS block longer or shorter than listed. Every
    attempt then gets the same file. On the last attempt, that size is accepted if every
    earlier attempt got it and it is a whole number of FITS blocks.

    Input:
        rejected_sizes    the sizes of the files downloaded by the earlier attempts.
        max_retries       the number of attempts at the download.
        filename          the file's name.

    Returns:    the size to accept, or None.
    """
    if (len(rejected_sizes) != max_retries - 1 or not rejected_sizes
            or len(set(rejected_sizes)) != 1 or not filename.endswith('.fits')):
        return None
    size = rejected_sizes[0]
    if size is None or size <= 0 or size % FITS_BLOCK_SIZE:
        return None
    return size

def download_mast_file_with_retries(uri, local_path, expected_size, session, logger,
                                    max_retries=RETRY):
    """Download one file from MAST with download_mast_file, retrying it if it fails (see
    with_retries). On the last attempt, a file of the same size as every earlier one is
    accepted even if MAST lists another size (see unlisted_size_to_accept); a WARNING
    is logged.

    Input:
        uri              the file's MAST data URI.
        local_path       the path to write.
        expected_size    the file size in bytes that MAST lists, or None if unknown.
        session          requests.Session to use; None for a new connection.
        logger           pdslogger to use.
        max_retries      the number of attempts; see with_retries.
    """
    filename = os.path.basename(uri)
    rejected_sizes = []

    def attempt():
        accepted_size = unlisted_size_to_accept(rejected_sizes, max_retries, filename)
        try:
            if accepted_size is None:
                return download_mast_file(uri, local_path, expected_size, session)
            return download_mast_file(uri, local_path, expected_size, session,
                                      accepted_size=accepted_size)
        except IncompleteDownloadError as error:
            rejected_sizes.append(error.size)
            raise

    size = with_retries(attempt, f'Download of {filename}', logger, max_retries)
    if expected_size is not None and size is not None and size != expected_size:
        logger.warning(f'{filename} is {size} bytes on all {max_retries} attempts, '
                       f'a whole number of FITS blocks; MAST lists {expected_size}; kept',
                       local_path)

def listed_size(row):
    """The size in bytes that MAST lists for a product row, or None if it lists none.

    Input:
        row    a MAST product row.

    Returns:    the size, or None.
    """
    try:
        size = row['size']
    except KeyError:
        return None
    if size is None or numpy.ma.is_masked(size):
        return None
    try:
        return int(size)
    except (TypeError, ValueError):
        return None

##########################################################################################
# Querying MAST
##########################################################################################

# Instruments whose observations are retrieved for a given proposal even when MAST does
# not flag the target as moving. MAST never sets mtFlag for FGS, and rarely for HSP.
NON_MOVING_INSTRUMENTS = ('FGS', 'HSP')

def is_retrievable_row(row):
    """Check if an observation row of a proposal should be retrieved: its target is
    flagged as moving, or its instrument is one of NON_MOVING_INSTRUMENTS.

    Input:
        row    an observation table row.

    Returns:    True if the observation should be retrieved.
    """
    try:
        if bool(row['mtFlag']):
            return True
    except (TypeError, ValueError, KeyError):   # masked or missing value
        pass

    instrument = str(row['instrument_name']).partition('/')[0].upper()
    return instrument in NON_MOVING_INSTRUMENTS

# Kinds of proposal that test the telescope rather than observe targets: orbital
# verification, calibration, science verification, servicing mission orbital
# verification, and engineering programs. The kind is the part of MAST's proposal_type
# before any "/", e.g., "OV" in "OV/WFC". MAST flags some of their targets as moving that
# are not solar system bodies, e.g., the anti-Sun pointings of 01478 and the standard star
# of 04123, but others observe planets, e.g., Saturn in 11055 (CAL/ACS) or Titan in 02145
# (SV/OLT). So their observations are retrieved only if they have a solar system target
# (see is_solar_system_classification).
TEST_PROPOSAL_TYPES = ('OV', 'CAL', 'SV', 'SMOV', 'ENG')

# MAST names servicing mission orbital verification programs by the servicing mission,
# not "SMOV": "SMC/FOS", "SM2/STIS", "SM3/ACS", "SM4/WFC3", "SME/OTA", etc.
SERVICING_MISSION_TYPE = re.compile(r'SM[0-9A-Z]$')

# Words of MAST's target_classification that describe a solar system target, e.g.,
# "PLANET; SATURN", "SOLAR SYSTEM;SATELLITE IO", "COMET 46P/WIRTANEN", or "OFFSET; PLANET
# MARS". The targets of test programs that are not solar system bodies are classified
# otherwise, e.g., "CALIBRATION;ANTISUN" or "OTHER; SLEW WHILE EXPOSING".
SOLAR_SYSTEM_CLASSIFICATION = re.compile(r'\b(SOLAR SYSTEM|PLANET|DWARF-PLANET|SATELLITE|'
                                         r'ASTEROID|COMET|KBO|KUIPER|TNO|RING|FEATURE|'
                                         r'TORUS)\b')

# Words of MAST's target_classification that describe an extragalactic target. MAST flags
# a few such targets as moving, e.g., the quasar 3C 47 ("GALAXY;") in 03858, an FOS program
# on quasars. No observation of any program the pipeline has retrieved, FGS and HSP
# included, is so classified except that one.
EXTRAGALACTIC_CLASSIFICATION = re.compile(r'\b(GALAXY|GALAXIES|QSO|QUASAR|AGN|SEYFERT|'
                                          r'BL LAC|BLAZAR|EXTRAGALACTIC)\b')

def _row_string(row, column):
    """The value of a column in an observation row, in upper case, or an empty string if
    it is missing or masked."""
    try:
        value = row[column]
    except KeyError:
        return ''
    if numpy.ma.is_masked(value):
        return ''
    return str(value).strip().upper()

def proposal_type_kind(row):
    """Return the kind of proposal an observation row belongs to: the part of MAST's
    proposal_type before any "/", in upper case, or an empty string if it is missing.

    Input:
        row    an observation table row.

    Returns:    the kind of proposal, e.g., "GO", "CAL", or "SM3".
    """
    return _row_string(row, 'proposal_type').partition('/')[0].strip()

def is_test_proposal_row(row):
    """Check if an observation row belongs to a program that tests the telescope: one of
    TEST_PROPOSAL_TYPES or a servicing mission orbital verification program.

    Input:
        row    an observation table row.

    Returns:    True if the observation belongs to a test program.
    """
    kind = proposal_type_kind(row)
    return kind in TEST_PROPOSAL_TYPES or bool(SERVICING_MISSION_TYPE.match(kind))

def is_solar_system_classification(row):
    """Check if MAST's target_classification of an observation row describes a solar
    system target.

    Input:
        row    an observation table row.

    Returns:    True if the classification names a solar system target; False if it
                does not or is missing.
    """
    return bool(SOLAR_SYSTEM_CLASSIFICATION.search(_row_string(row,
                                                               'target_classification')))

def is_rejected_test_row(row):
    """Check if an observation row should not be retrieved because it belongs to a program
    that tests the telescope and its target is not a solar system body. An observation
    of a science program, or one without a proposal_type, is never rejected here.

    Input:
        row    an observation table row.

    Returns:    True if the observation should not be retrieved.
    """
    return is_test_proposal_row(row) and not is_solar_system_classification(row)

def is_extragalactic_row(row):
    """Check if MAST's target_classification of an observation row describes an
    extragalactic target, which is never retrieved, whatever kind of program observed it.

    Input:
        row    an observation table row.

    Returns:    True if the classification names an extragalactic target; False if it
                does not or is missing.
    """
    return bool(EXTRAGALACTIC_CLASSIFICATION.search(
                    _row_string(row, 'target_classification')))

def remove_extragalactic_rows(table, logger=None):
    """Return a copy of an observation table without the observations of extragalactic
    targets (see is_extragalactic_row), logging each proposal from which any were removed.

    Input:
        table     an observation table from MAST query.
        logger    pdslogger to use; None for default EasyLogger.

    Returns:    the table without the extragalactic observations.
    """
    logger = logger or pdslogger.EasyLogger()
    rejected = defaultdict(set)
    for row in table:
        if is_extragalactic_row(row):
            rejected[str(row['proposal_id'])].add(f'{row["target_name"]} '
                                                  f'({row["target_classification"]})')
    if not rejected:
        return table

    for (proposal_id, targets) in sorted(rejected.items()):
        logger.info(f'Skip proposal {proposal_id} observations of extragalactic targets: '
                    + ', '.join(sorted(targets)))
    return filter_table(lambda row: not is_extragalactic_row(row), table)

def remove_rejected_test_rows(table, logger=None):
    """Return a copy of an observation table without the observations rejected by
    is_rejected_test_row, logging each proposal from which any were removed.

    Input:
        table     an observation table from MAST query.
        logger    pdslogger to use; None for default EasyLogger.

    Returns:    the table without the rejected observations.
    """
    logger = logger or pdslogger.EasyLogger()
    rejected = defaultdict(set)
    for row in table:
        if is_rejected_test_row(row):
            key = (str(row['proposal_id']), str(row['proposal_type']))
            rejected[key].add(str(row['target_name']))
    if not rejected:
        return table

    for ((proposal_id, proposal_type), targets) in sorted(rejected.items()):
        logger.info(f'Skip proposal {proposal_id} ({proposal_type}) observations of '
                    f'targets other than solar system bodies: {", ".join(sorted(targets))}')
    return filter_table(lambda row: not is_rejected_test_row(row), table)

def query_mast_slice(proposal_id=None,
                     instrument=None,
                     start_date=START_DATE,
                     end_date=END_DATE,
                     logger=None,
                     max_retries=RETRY,
                     testing=False):
    """Return a slice of MAST database as a table object with a given proposal id,
    instrument, start_date, and end_date.

    Only moving-target observations are returned, except that when a proposal id is
    given, the observations of NON_MOVING_INSTRUMENTS (FGS, HSP) are returned as well,
    whatever their target. Observations of programs that test the telescope (orbital
    verification, calibration, etc.) are returned only if their target is a solar system
    body; see is_rejected_test_row. Observations of extragalactic targets are never
    returned; see is_extragalactic_row.

    Input:
        proposal_id    a proposal id.
        instrument     a instrument name.
        start_date     observation start datetime.
        end_date       observation end datetime.
        logger         pdslogger to use; None for default EasyLogger.
        max_retries    number of attempts at the query; see with_retries.

    Returns:    a slice of MAST database as a table object.

    Raises:     RuntimeError if every attempt at the query fails.
    """
    logger = logger or pdslogger.EasyLogger()
    start_date = ymd_tuple_to_mjd(start_date)
    end_date = ymd_tuple_to_mjd(end_date)
    logger.info('Query MAST: run query_mast_slice')

    query_params = {
        'dataRights': 'PUBLIC',
        'obs_collection': ['HST'],
        # 't_obs_release': (start_date, end_date),
        'mtFlag': True
    }

    # For a single proposal, query every observation and filter locally, so that the
    # unflagged FGS and HSP observations are kept.
    filter_locally = proposal_id is not None
    if proposal_id is not None:
        formatted_proposal_id = get_formatted_proposal_id(proposal_id)
        query_params['proposal_id'] = formatted_proposal_id
        del query_params['mtFlag']
    if instrument is not None:
        query_params['instrument_name'] = str(instrument)
    if start_date is not None and end_date is not None:
        query_params['t_obs_release'] = (start_date, end_date)

    def query():
        if testing and max_retries > 1:
            raise ConnectionError
        return Observations.query_criteria(**query_params)

    try:
        table = with_retries(query, 'MAST query', logger, max_retries)
    except RETRYABLE_ERRORS as e:
        logger.exception(e)
        raise RuntimeError(f'Query MAST failed after {max_retries} attempt(s): '
                           f'{type(e).__name__}: {e}') from e

    if filter_locally and len(table):
        table = filter_table(is_retrievable_row, table)
    if len(table):
        table = remove_rejected_test_rows(table, logger)
    if len(table):
        table = remove_extragalactic_rows(table, logger)
    return table

def query_program_observations(proposal_id, logger=None, max_retries=RETRY):
    """Return MAST's table of every public HST observation of a program, unfiltered,
    retrying the query if it fails (see with_retries).

    Input:
        proposal_id    a proposal id.
        logger         pdslogger to use; None for default EasyLogger.
        max_retries    number of attempts at the query.

    Returns:    the observation table.
    """
    formatted_proposal_id = get_formatted_proposal_id(proposal_id)
    return with_retries(lambda: Observations.query_criteria(
                            obs_collection=['HST'], dataRights='PUBLIC',
                            proposal_id=formatted_proposal_id),
                        'MAST query', logger, max_retries)

def filter_table(row_predicate, table):
    """Return a copy of the filtered table object based on the return of row_predicate.

    Input:
        row_predicate    a function with the condition used to filter the table.
        table            target table to be filtered.

    Returns:    a copy of the filtered table object based on the return of row_predicate.
    """
    to_delete = [n for (n, row) in enumerate(table) if not row_predicate(row)]
    copy = table.copy()
    copy.remove_rows(to_delete)
    return copy

def is_accepted_instrument_letter_code(row):
    """Check if a product row has accepted letter code in the first letter of the
    product filename.

    Input:
        row    an observation table row.

    Returns:    a boolean to indicate if a product row has accepted letter code in the
                first letter of the product filename.
    """
    return row['obs_id'][0].lower() in ACCEPTED_LETTER_CODES

def is_browse_row(row):
    """Check if a product row is a JPEG or PNG preview (browse) file.

    Input:
        row    an observation table row.

    Returns:    True if the product file name has a browse product extension.
    """
    _, _, ext = str(row['productFilename']).rpartition('.')
    return ext.lower() in BROWSE_PROD_EXT

def is_accepted_instrument_suffix(row):
    """Check if a product row has an accepted suffix. A FITS or other data file is
    accepted if its suffix is archived for its instrument; a JPEG or PNG preview is
    accepted if the FITS product it depicts is archived.

    Input:
        row    an observation table row.

    Returns:    a boolean to indicate if a product row has an accepted suffix.
    """
    suffix = get_suffix(row)
    instrument_id = get_instrument_id_from_table_row(row)
    if instrument_id is None:
        # skip files starting with "HST..."
        return False
    if is_browse_row(row):
        return is_accepted_browse_suffix(suffix, instrument_id)
    return suffix in ACCEPTED_SUFFIXES[instrument_id]

def is_trl_suffix(row):
    """Check if a product row has trl in the productSubGroupDescription field
    of the table.

    Input:
        row    an observation table row.

    Returns:    a boolean to indicate if a product row has trl in the
                productSubGroupDescription field of the table.
    """
    return get_suffix(row) == 'trl'

def is_targeted_visit(row, visit):
    """Check if a product row is related to a given visit.

    Input:
        row      an observation table row.
        visit    two character visit.

    Returns:    a boolean to indicate if a product row is related to a given visit.
    """
    filename = row['productFilename']
    format_term = get_format_term(filename)
    return get_visit(format_term) == str(visit)

def get_instrument_id_from_table_row(row):
    """Return the instrument id for a given product row.

    Input:
        row    an observation table row.

    Returns:    the instrument id.
    """
    try:
        return INSTRUMENT_FROM_LETTER_CODE[row['obs_id'][0].lower()]
    except KeyError: # For file name starts with "H", we skip the row
        return None

def get_suffix(row):
    """Return the product file suffix for a given product row.

    Input:
        row    an observation table row.

    Returns:    the suffix of the product file.
    """
    suffix = str(row['productSubGroupDescription']).lower()
    # For files like .jpg or .png, this will be '--', so we derive the suffix from the file
    # name: everything after the IPPPSSOOT, e.g., "x1dsum1" from "ld8x01010_x1dsum1.png".
    if suffix == '--':
        filename = str(row['productFilename'])
        fname, _, _ = filename.rpartition('.')
        _, _, suffix = fname.partition('_')
        return suffix.lower()
    else:
        return suffix

def get_product_list(table, logger=None):
    """Return MAST's list of products for an observation table, retrying the request if
    it fails (see with_retries).

    Input:
        table     an observation table from MAST query.
        logger    pdslogger to use; None for default EasyLogger.

    Returns:    the product table.
    """
    return with_retries(lambda: Observations.get_product_list(table),
                        'MAST product list', logger)

def get_filtered_products(table, visit=None, logger=None):
    """Return product rows of an observation table with accepted instrument letter code
    and suffxes. If visit is specified, only return the product rows of the targeted
    visit.

    Input:
        table    an observation table from MAST query.
        visit    two character visit.
        logger   pdslogger to use; None for default EasyLogger.

    Returns:    the product rows of an observation table with accepted instrument letter
                code and suffxes. If visit is specified, only return the product rows
                of the targeted visit.
    """
    result = get_product_list(table, logger)
    result = filter_table(is_accepted_instrument_letter_code, result)
    result = filter_table(is_accepted_instrument_suffix, result)
    if visit is not None:
        # to_delete = [n for (n, row) in enumerate(result) if not
        # is_targeted_visit(row, visit)]
        to_delete = []
        for (n, row) in enumerate(result):
            if not is_targeted_visit(row, visit):
                to_delete.append(n)
        copy = result.copy()
        copy.remove_rows(to_delete)
        result = copy
    return result

def get_trl_products(table, logger=None):
    """Return product rows of an observation table with trl suffix.

    Input:
        table    an observation table from MAST query.
        logger   pdslogger to use; None for default EasyLogger.

    Returns:    the product rows of an observation table with trl suffix.
    """
    result = get_product_list(table, logger)
    result = filter_table(is_accepted_instrument_letter_code, result)
    result = filter_table(is_trl_suffix, result)
    return result

def tmp_download_filename(row):
    """Return a temporary download basename with DOWNLOAD_TMP_PREFIX prepended.

    Input:
        row    a MAST product row with productFilename.

    Returns:    temporary basename used during download.
    """
    return f'{DOWNLOAD_TMP_PREFIX}{row["productFilename"]}'

def download_files(table, dir, logger=None, testing=False, filename_fn=None,
                   max_retries=RETRY):
    """Download files from MAST for a given product table.

    Each file is downloaded with timeouts and retried on its own if it fails (see
    download_mast_file and with_retries). A file already present at its download path,
    with the size MAST lists for it, is kept rather than downloaded again; this is how a
    retry of a visit whose download failed resumes, since its complete files keep their
    temporary names (see filename_fn).

    Input:
        table          product rows from MAST (e.g. get_product_list output).
        dir            directory to store downloaded files.
        logger         pdslogger to use; None for default EasyLogger.
        testing        skip actual downloads when True.
        filename_fn    optional callable(row) -> str; basename for each file.
        max_retries    number of attempts at each file; see with_retries.

    Returns:    the number of files downloaded, not counting those kept.
    """
    logger = logger or pdslogger.EasyLogger()
    # When there is 0 product row from query result, we don't create the directory
    if len(table) == 0:
        logger.warn('Empty result from MAST query')
        return 0
    os.makedirs(dir, exist_ok=True)

    logger.info(f'Downloading files to {dir}')
    if testing:
        return 0

    downloaded = 0
    kept = 0
    try:
        base_dir = os.path.join(dir.rstrip('/'), 'mastDownload')
        with requests.Session() as session:
            for row in table:
                product_dir = os.path.join(base_dir, row['obs_collection'], row['obs_id'])
                os.makedirs(product_dir, exist_ok=True)

                product_fname = os.path.basename(row['productFilename'])
                fname = filename_fn(row) if filename_fn else product_fname
                local_path = os.path.join(product_dir, fname)
                size = listed_size(row)

                if (size is not None and os.path.isfile(local_path)
                        and os.path.getsize(local_path) == size):
                    logger.info(f'Already downloaded, kept: {local_path}')
                    kept += 1
                    continue

                download_mast_file_with_retries(row['dataURI'], local_path, size,
                                                session, logger, max_retries)
                downloaded += 1

        logger.info(f'Downloading files to {dir} has completed! '
                    f'{downloaded} downloaded, {kept} kept from an earlier attempt')
    except Exception:
        logger.exception(f'Error happened during downloading files to {dir}')
        raise

    return downloaded

def rename_tmp_prefixed_downloads(download_dir, tmp_prefix='tmp_', logger=None):
    """Rename files under download_dir/mastDownload by removing tmp_prefix.

    Used after downloads that use a temporary filename prefix so partial files
    are not mistaken for final products until the download completes.

    Input:
        download_dir    directory passed to download_files.
        tmp_prefix      prefix to strip from each downloaded basename.
        logger          pdslogger to use; None for default EasyLogger.
    """
    logger = logger or pdslogger.EasyLogger()
    base_dir = os.path.join(download_dir.rstrip('/'), 'mastDownload')
    if not os.path.isdir(base_dir):
        return

    for root, _dirs, files in os.walk(base_dir):
        for fname in files:
            if not fname.startswith(tmp_prefix) or fname.endswith(PARTIAL_DOWNLOAD_SUFFIX):
                continue
            src = os.path.join(root, fname)
            dst = os.path.join(root, fname[len(tmp_prefix):])
            os.replace(src, dst)
            logger.info(f'Renamed downloaded file {fname} to {fname[len(tmp_prefix):]}')

def remove_partial_downloads(download_dir, logger=None):
    """Remove the partial files (PARTIAL_DOWNLOAD_SUFFIX) left under
    download_dir/mastDownload by an interrupted download, e.g., one whose process was
    killed.

    Input:
        download_dir    directory passed to download_files.
        logger          pdslogger to use; None for default EasyLogger.

    Returns:    the number of files removed.
    """
    logger = logger or pdslogger.EasyLogger()
    base_dir = os.path.join(download_dir.rstrip('/'), 'mastDownload')
    removed = 0
    for root, _dirs, files in os.walk(base_dir):
        for fname in files:
            if fname.endswith(PARTIAL_DOWNLOAD_SUFFIX):
                os.remove(os.path.join(root, fname))
                logger.info(f'Removed partial download {fname}')
                removed += 1
    return removed
