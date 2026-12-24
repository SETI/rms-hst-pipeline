##########################################################################################
# hst_helper/__init__.py
#
# This file contains gobal variables shared between multiple tasks.
# The module contains different helper functions used in multiple tasks.
##########################################################################################

import datetime
import os
from collections import defaultdict

from hst_pipeline.product_labels.suffix_info import BROWSE_EXTENSIONS, LABEL_SUFFIX

# default range of MAST release dates (t_obs_release) in query MAST constraints. The end
# date is far enough in the future that it doesn't exclude any released data, unless the
# HST_END_DATE environment variable (YYYY-MM-DD) overrides it; the tests set it, so that
# the archive's contents, and the MAST query counts they assert, stay fixed.
START_DATE = (1900, 1, 1)
DEFAULT_END_DATE = (2100, 1, 1)


def _read_end_date():
    """Return the latest MAST release date to include in queries.

    Returns:    a (year, month, day) tuple, from HST_END_DATE if it is set and not empty,
                otherwise DEFAULT_END_DATE.

    Raises:
        ValueError    if HST_END_DATE is not a valid YYYY-MM-DD date.
    """
    value = os.environ.get('HST_END_DATE', '').strip()
    if not value:
        return DEFAULT_END_DATE
    try:
        date = datetime.date.fromisoformat(value)
    except ValueError:
        raise ValueError(f'HST_END_DATE must be a YYYY-MM-DD date, not {value!r}') from None
    return (date.year, date.month, date.day)


END_DATE = _read_end_date()

# Number of attempts at each request to MAST (a query, a product list, or one file's
# download) before giving up; see query_utils.with_retries.
RETRY = 5

# file directories, taken from the environment. Every variable below is required; see
# _read_hst_dir() for what happens when one is missing.
_REQUIRED_ENV = (
    ('staging',  'HST_STAGING',  'where files downloaded from MAST are staged'),
    ('pipeline', 'HST_PIPELINE', 'where logs, program info, and the task queue database live'),
    ('bundles',  'HST_BUNDLES',  'where the final deliverable bundles are written'),
)


class MissingEnvironmentError(RuntimeError):
    """Raised at import time when a required environment variable is not set."""


def _read_hst_dir():
    """Return the HST_DIR mapping, or report every missing environment variable at once.

    Returns:
        a dict keyed by 'staging', 'pipeline', and 'bundles', holding the directory
        named by the corresponding environment variable.

    Raises:
        MissingEnvironmentError    if any required variable is unset, naming all of the
                                   missing ones rather than only the first.
    """
    hst_dir = {}
    missing = []
    for key, var, purpose in _REQUIRED_ENV:
        value = os.environ.get(var)
        if value:
            hst_dir[key] = value
        else:
            missing.append((var, purpose))

    if missing:
        lines = ['The HST pipeline requires the following environment '
                 f'variable{"s" if len(missing) > 1 else ""} to be set:', '']
        width = max(len(var) for var, _ in missing)
        lines += [f'    {var:<{width}}  {purpose}' for var, purpose in missing]
        lines += ['', 'For example:', '']
        lines += [f'    export {var}=/path/to/{var.split("_", 1)[1].lower()}'
                  for var, _ in missing]
        lines += ['', 'See the README for details. No pipeline module can be '
                  'imported until they are set.']
        raise MissingEnvironmentError('\n'.join(lines))

    return hst_dir


HST_DIR = _read_hst_dir()

# suffixes for proposal files
DOCUMENT_EXT = ('apt', 'pdf', 'pro', 'prop')
DOCUMENT_EXT_FOR_CITATION_INFO = ('apt', 'pro')

# Fallback source of citation info for early programs with no .apt or .pro file: the MAST
# proposal search page, saved in the pipeline directory as <nnnnn>.html. Like the proposal
# files, it is copied into the bundle's document collection.
MAST_PROPOSAL_URL = 'https://archive.stsci.edu/proposal_search.php?id={}&mission=hst'
MAST_PROPOSAL_SUFFIX = '.html'

# The last fallback, for programs whose MAST proposal search page is empty: a summary of
# MAST's observation records of the program (title, PI, proposal type, and the date of the
# last observation), saved in the pipeline directory as <nnnnn>-mast-observations.json.
# It is not delivered, so such a program's document collection holds only the handbooks.
MAST_OBSERVATIONS_SUFFIX = '-mast-observations.json'

# PDS4 document_standard_id of each kind of file in the document collection
DOCUMENT_STANDARD_IDS = {
    'apt' : 'UTF-8 Text',       # APT XML
    'html': 'HTML',             # MAST proposal search page
    'pdf' : 'PDF',
    'pro' : '7-Bit ASCII Text',
    'prop': '7-Bit ASCII Text',
}

# The HST handbooks bundle, whose document collection holds the data and instrument
# handbooks. Each program's document collection includes those for its instruments as
# secondary members. Its path comes from the HST_HANDBOOKS environment variable, read when
# the document collection is built; see finalize_document.get_handbooks_dir().
HANDBOOKS_ENV = 'HST_HANDBOOKS'
HANDBOOKS_COLLECTION = 'document'

# A handbook is selected for each instrument named by a keyword in its label's
# Citation_Information (see finalize_document.get_handbook_files()). Every instrument has
# a data handbook and an instrument handbook, whose labels have these LIDs; the bundle,
# collection, and product labels refer to them.
HANDBOOK_LID = 'urn:nasa:pds:hst_handbooks:document:{inst}-{kind}-handbook'
HANDBOOK_KINDS = ('data', 'instrument')

# File names
PRODUCTS_FILE = 'products.txt'
TRL_CHECKSUMS_FILE = 'trl_checksums.txt'

# A visit's PRODUCTS_FILE and TRL_CHECKSUMS_FILE describe the files as of its last
# labeling. hst-query-products writes newer lists with this suffix appended; they replace
# the old ones only when hst-label-products has labeled the visit (see
# fs_utils.commit_visit_lists), so a visit whose retrieval or labeling never finished is
# found changed again on the next query.
VISIT_LISTS = (PRODUCTS_FILE, TRL_CHECKSUMS_FILE)
PENDING_SUFFIX = '.pending'

# Instrument ids dictionary, keyed by propoposal id and store the list of instrument ids
INST_ID_DICT = defaultdict(set)

# Citation info dictionary, keyed by proposal id nad store the citation info of a
# proposal id
CITATION_INFO_DICT = {}

# Target identifications dictionary, keyed by propoposal id and store the list of target
# id info
TARG_ID_DICT = defaultdict(list)

# Version id dictionary keyed by proposal id and store a internal dictionary keyed by
# file name with the version id as the value.
# TODO: construct this when we determine the vid for all files, for now put 1.0
VID_DICT = defaultdict(dict)

# The following dictionaries are keyed by proposal id and store internal dictionaries
# keyed by collection name with the label data (roll up start/stop time, instrument
# params, primary results, and records as the values.
TIME_DICT = defaultdict(dict)
INST_PARAMS_DICT = defaultdict(dict)
PRIMARY_RES_DICT = defaultdict(dict)
RECORDS_DICT = defaultdict(dict)

# The schemas the labels use: PDS4 Information Model 1.26.0.0 (1Q00), the HST dictionary
# 1.1.0.0 (1M00_1100, built on IM 1.22), and the Display dictionary 1.5.1.0
# (1Q00_1510). They are the schema collection's secondary members, by the LIDVIDs of
# their labels in the PDS system bundle. The HST and Display schemas also ship in xml/,
# for validate-pdart, and the templates name them; change all of these together. For
# now, xml/ holds HST dictionary 1.2.0.0 (1M00_1200), which allows a gyroscope_mode of 1
# and a nil exposure_type, and validate-pdart validates against it.
INFORMATION_MODEL_VERSION = '1.26.0.0'
PDS4_SHORT_VERSION = '1Q00'
HST_SHORT_VERSION = '1M00_1100'
DISP_SHORT_VERSION = '1Q00_1510'
PDS4_LIDVID = 'S,urn:nasa:pds:system_bundle:xml_schema:pds-xml_schema_1.26.0.0::1.0'
HST_LIDVID = 'S,urn:nasa:pds:system_bundle:xml_schema:hst-xml_schema_1.22.0.0_1.1.0::1.0'
DISP_LIDVID = ('S,urn:nasa:pds:system_bundle:xml_schema:'
               'disp-xml_schema_1.26.0.0_1.5.1.0::1.0')

# Collection names in the bundles
COL_NAME_PREFIX = ['data_', 'miscellaneous_', 'browse_']

# MAST download directory name
MAST_DOWNLOAD_DIRNAME = 'mastDownload'

# Suffix of each program directory under HST_BUNDLES: <HST_BUNDLES>/hst_<nnnnn>-deliverable/
DELIVERABLE_SUFFIX = '-deliverable'

# Prefix for files while downloading; stripped after all downloads succeed. A file with
# this prefix is a complete download kept for a retry of its visit.
DOWNLOAD_TMP_PREFIX = 'tmp_'

# Suffix of a file still being downloaded
PARTIAL_DOWNLOAD_SUFFIX = '.part'

# Browse product files extension
BROWSE_PROD_EXT = list(BROWSE_EXTENSIONS)

# For citation info, need to fake it to something that will pass the XsdValidator.jar
# for now. required pattern for dummy value: 10\\.\\S+/\\S+
DOI = '10.1/2'
