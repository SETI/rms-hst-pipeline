##########################################################################################
# finalize_context.py
#
# Create context directory, collection csv & label, and investigation label.
#
# Like PDS's own context bundle, the context collection keeps each type of context
# product in a directory of its own, named for the type in its LID
# (urn:nasa:pds:context:<type>:<name>), and names each label <name>_<vid>.lblx:
# context/investigation/individual.hst_<nnnnn>_1.0.lblx, and the target labels that
# create_target_label writes, e.g., context/target/comet.2i_borisov_1.0.lblx. The
# collection label and inventory stay at the top of context/.
##########################################################################################

import os
import shutil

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
# The subdirectories of context/ for the context product labels written into a bundle
INVESTIGATION_DIR = 'investigation'
TARGET_DIR = 'target'

def finalize_hst_context_directory(proposal_id, data_dict, logger=None, testing=False):
    """With a given proposal id, create context directory in the final bundle. These are
    the actions performed:

    1. Create context directory, removing the context product labels of an earlier
       finalize (those of targets are written again by create_target_label).
    2. Create context csv.
    3. create context xml label.
    4. create individual hst xml label, in context/investigation/.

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

    # Create context directory
    logger.info(f'Create context directory for proposal id: {proposal_id}')
    _, context_dir = create_col_dir_in_bundle(proposal_id, 'context', testing)
    remove_context_product_labels(context_dir, logger)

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
    inv_label = investigation_label_name(proposal_id, version_id)
    inv_lbl = create_collection_label(proposal_id, 'context', ctx_data_dict,
                                      inv_label, INV_LABEL_TEMPLATE,
                                      logger, testing)

    return (ctxt_col_lbl, inv_lbl)

def investigation_label_name(proposal_id, version_id):
    """The path, relative to context/, of a program's investigation label.

    Inputs:
        proposal_id    a proposal id.
        version_id     the label's version, a tuple such as (1, 0).

    Returns:    e.g., 'investigation/individual.hst_09738_1.0.lblx'.
    """
    formatted_proposal_id = get_formatted_proposal_id(proposal_id)
    return (f'{INVESTIGATION_DIR}/individual.hst_{formatted_proposal_id}_'
            f'{version_id[0]}.{version_id[1]}{LABEL_SUFFIX}')

def remove_context_product_labels(context_dir, logger=None):
    """Remove the context product labels of an earlier finalize: every file at the top
    of context/ but the collection label and inventory (where labels were written before
    they had subdirectories), and the investigation and target subdirectories.

    Inputs:
        context_dir    context directory path.
        logger         pdslogger to use; None for default EasyLogger.
    """
    logger = logger or pdslogger.EasyLogger()
    for name in sorted(os.listdir(context_dir)):
        path = os.path.join(context_dir, name)
        if name in (INVESTIGATION_DIR, TARGET_DIR) and os.path.isdir(path):
            shutil.rmtree(path)
        elif name not in (COL_CTXT_LABEL, CSV_FILENAME) and os.path.isfile(path):
            os.remove(path)
        else:
            continue
        logger.info('Earlier context product label(s) removed', path)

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
