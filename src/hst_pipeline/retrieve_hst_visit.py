##########################################################################################
# retrieve_hst_visit.py
#
# retrieve_hst_visit is the main function called in retrieve_hst_visit pipeline task
# script. It will download all identified files from MAST to
# <HST_STAGING>/hst_<nnnnn>/visit_<ss>/ directory.
##########################################################################################

import pdslogger

from hst_pipeline.hst_helper import DOWNLOAD_TMP_PREFIX
from hst_pipeline.hst_helper.fs_utils import (discard_pending_visit_lists,
                                              get_program_dir_path)
from hst_pipeline.hst_helper.query_utils import (download_files,
                                                 get_filtered_products,
                                                 query_mast_slice,
                                                 remove_partial_downloads,
                                                 rename_tmp_prefixed_downloads,
                                                 tmp_download_filename)

def retrieve_hst_visit(proposal_id, visit, logger=None, testing=False):
    """Retrieve all accepted files for a given proposal id & visit.

    Inputs:
        proposal_id    a proposal id.
        visit          two character visit.
        logger         pdslogger to use; None for default EasyLogger.
        testing        the flag used to determine if we are calling the function for
                       testing purpose with the test directory.

    Returns:    the number of files downloaded.
    """
    logger = logger or pdslogger.EasyLogger()

    logger.info(f'Retrieve hst visit with proposal id: {proposal_id} & visit: {visit}')
    try:
        proposal_id = int(proposal_id)
    except ValueError:
        logger.exception(ValueError)
        raise ValueError(f'Proposal id: {proposal_id} is not valid.')

    # Query MAST
    table = query_mast_slice(proposal_id=proposal_id, logger=logger)
    if len(table) == 0:
        # Nothing to retrieve, e.g., a calibration program; see query_mast_slice
        logger.info(f'No observations of {proposal_id} to retrieve')
        return 0

    filtered_products = get_filtered_products(table, visit, logger)
    files_dir = get_program_dir_path(proposal_id, visit, 'staging', testing)

    try:
        # Download all accepted files
        logger.info(f'Download accepted products to {files_dir}')
        download_files(filtered_products, files_dir, logger, testing,
                       filename_fn=tmp_download_filename)
        rename_tmp_prefixed_downloads(files_dir, DOWNLOAD_TMP_PREFIX, logger)
    except: #pragma: no cover
        # Downloading failed; discard the visit's pending lists, so that the next query
        # finds the visit changed again. The files downloaded completely keep their
        # temporary names, so they are not mistaken for a finished download, and the
        # retry keeps them instead of downloading them again; only partial files are
        # removed.
        remove_partial_downloads(files_dir, logger)
        discard_pending_visit_lists(proposal_id, visit)

        logger.exception(f'MAST files downlaod failure for {proposal_id}')
        raise

    return len(filtered_products)
