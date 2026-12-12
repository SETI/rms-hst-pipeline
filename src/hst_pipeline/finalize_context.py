##########################################################################################
# finalize_context.py
#
# Create context directory, collection csv & label, and investigation label.
##########################################################################################

import pdslogger

from hst_pipeline.hst_helper import LABEL_SUFFIX
from hst_pipeline.hst_helper.fs_utils import (create_col_dir_in_bundle,
                                              get_formatted_proposal_id)
from hst_pipeline.hst_helper.general_utils import (create_collection_label,
                                                   create_csv,
                                                   get_mod_history_from_label)

CSV_FILENAME = 'collection_context.csv'
HOST_LID = 'urn:nasa:pds:context:instrument_host:spacecraft.hst'
INSTRUMENT_LID_PREFIX = 'urn:nasa:pds:context:instrument:hst.'
INVESTIGATION_LID_PREFIX = 'urn:nasa:pds:context:investigation:individual.hst_'
COL_CTXT_LABEL = 'collection_context' + LABEL_SUFFIX
COL_CTXT_LABEL_TEMPLATE = 'CONTEXT_COLLECTION_LABEL' + LABEL_SUFFIX
INV_LABEL_TEMPLATE = 'INVESTIGATION_LABEL' + LABEL_SUFFIX

def finalize_hst_context_directory(proposal_id, data_dict, logger=None, testing=False):
    """With a given proposal id, create context directory in the final bundle. These are
    the actions performed:

    1. Create context directory.
    2. Create context csv.
    3. create context xml label.
    4. create individual hst xml label.

    Inputs:
        proposal_id    a proposal id.
        data_dict      a data dictionary used to create the label.
        logger         pdslogger to use; None for default EasyLogger.
        testing        the flag used to determine if we are calling the function for
                       testing purpose with the test directory.

    Returns:    a tuple of the path of context collection label and the path of
                investigation label.
    """
    logger = logger or pdslogger.EasyLogger()
    logger.info(f'Label hst context directory with proposal id: {proposal_id}')
    try:
        proposal_id = int(proposal_id)
    except ValueError:
        logger.exception(ValueError)
        raise ValueError(f'Proposal id: {proposal_id} is not valid.')

    formatted_proposal_id = get_formatted_proposal_id(proposal_id)

    # Create context directory
    logger.info(f'Create context directory for proposal id: {proposal_id}')
    _, context_dir = create_col_dir_in_bundle(proposal_id, 'context', testing)

    version_id = (1, 0)
    col_ctxt_label_path = f'{context_dir}/{COL_CTXT_LABEL}'
    mod_history = get_mod_history_from_label(col_ctxt_label_path, version_id)

    # Number of document inventory:
    # num of target LIDs + inst ids + inst_host + investigation
    records_num = (len(get_target_lids(data_dict['target_identifications'])) +
                   len(data_dict['inst_id_li']) + 2)

    ctx_data_dict = {
        'collection_name': 'context',
        'version_id': version_id,
        'csv_filename': CSV_FILENAME,
        'records_num': records_num,
        'mod_history': mod_history,
    }
    # ctx_data_dict.update(data_dict)
    ctx_data_dict = {**data_dict, **ctx_data_dict}


    # Create context collection csv
    create_context_collection_csv(proposal_id, context_dir, ctx_data_dict, logger)
    # Create context collection label
    ctxt_col_lbl = create_collection_label(proposal_id, 'context', ctx_data_dict,
                                           COL_CTXT_LABEL, COL_CTXT_LABEL_TEMPLATE,
                                           logger, testing)

    # Create investigation label
    inv_label = f'individual.hst_{formatted_proposal_id}{LABEL_SUFFIX}'
    inv_lbl = create_collection_label(proposal_id, 'context', ctx_data_dict,
                                      inv_label, INV_LABEL_TEMPLATE,
                                      logger, testing)

    return (ctxt_col_lbl, inv_lbl)

def create_context_collection_csv(proposal_id, context_dir, data_dict, logger=None):
    """With a given proposal id, path to context dir and data dictionary, create
    context collection csv in the final bundle. Each member is secondary and listed by
    LID, with no VID: the instruments, the instrument host, the investigation, and the
    targets.

    Inputs:
        proposal_id    a proposal id.
        context_dir    context directory path.
        data_dict      data dictonary to fill in the label template.
        logger         pdslogger to use; None for default EasyLogger.
    """
    logger = logger or pdslogger.EasyLogger()
    logger.info(f'Create context collection csv with proposal id: {proposal_id}')
    formatted_proposal_id = get_formatted_proposal_id(proposal_id)

    # Set collection csv filename
    collection_context_csv = f'{context_dir}/{CSV_FILENAME}'

    # Every member is secondary, its primary collection being PDS's own context
    # collection, even a target label written into this collection (see
    # create_target_label), so it is listed by LID, which means its latest version
    lids = [f'{INSTRUMENT_LID_PREFIX}{inst.lower()}' for inst in data_dict['inst_id_li']]
    lids += [HOST_LID,
             f'{INVESTIGATION_LID_PREFIX}{formatted_proposal_id}']
    lids += get_target_lids(data_dict['target_identifications'])
    collection_context_data = [['S', lid] for lid in lids]

    create_csv(collection_context_csv, collection_context_data, logger)


def get_target_lids(target_ids):
    """The distinct LIDs of the given target identifications, in order of appearance.

    A target identified in several observations appears once per variant of its
    identification, e.g., with different alternate designations, but it is one member of
    the context collection.

    Inputs:
        target_ids    a list of target identification dictionaries, each with a 'lid'
                      that is a full LID, beginning with "urn:nasa:pds:context:target:".

    Returns:    a list of LID strings.
    """
    lids = []
    for targ in target_ids:
        if targ['lid'] not in lids:
            lids.append(targ['lid'])

    return lids
