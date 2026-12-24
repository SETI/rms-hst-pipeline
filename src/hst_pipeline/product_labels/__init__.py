##########################################################################################
# product_labels/__init__.py
##########################################################################################

import datetime
import fnmatch
import os
import pathlib
import re
import sys
from collections import defaultdict

import astropy.io.fits as pyfits
import pdslogger

from . import suffix_info
from .suffix_info             import LABEL_SUFFIX
from .date_support            import (get_header_date,
                                      get_trl_timetags,
                                      merge_trl_timetags,
                                      get_label_retrieval_date,
                                      get_file_creation_date,
                                      set_file_timestamp)
from .hdu_data_descriptions   import fill_hdu_data_descriptions
from .hdu_dictionary_support  import fill_hdu_dictionary, repair_hdu_dictionaries
from .hst_dictionary_support  import fill_hst_dictionary
from .get_time_coordinates    import get_time_coordinates, get_bintable_time_coordinates
from .nan_support             import get_nan_hdus, cmp_ignoring_nans
from .wavelength_ranges       import wavelength_ranges
from .xml_support             import get_modification_history, get_target_identifications

from hst_pipeline.target_support        import hst_target_identifications
from pdstemplate import PdsTemplate

DEBUG_DESCRIPTIONS = False

this_dir = os.path.split(suffix_info.__file__)[0]
TEMPLATE_PATH = this_dir + '/../templates/PRODUCT_LABEL' + LABEL_SUFFIX

# From https://archive.stsci.edu/hlsp/ipppssoot.html, valid last chars of the IPPPSSOOT
STANDARD_TRANSMISSION_TAILS = {'b', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't'}

# This needs to be updated the program is revised
LABEL_VERSION = '1.0'
timetag = max(os.path.getmtime(__file__), os.path.getmtime(TEMPLATE_PATH))
LABEL_DATE = datetime.datetime.fromtimestamp(timetag).strftime("%Y-%m-%d")

def label_hst_fits_directories(directories, root='', *,
                               match_pattern = '',
                               old_directories = [],
                               old_root = '',
                               retrieval_date = '',
                               logger = None,
                               reset_dates = True):
    """Process one or more directories of HST FITS files, returning the information needed
    for all of their PDS4 labels as a dictionary keyed by the basenames.

    Input:
        directories         directory path or a list of directory paths.
        root                optional path to prepend to each directory path.
        match_pattern       optional fnmatch pattern to use to filter the files processed.
        old_directories     directory path containing the previous versions of the same
                            FITS files.
        old_root            optional path to prepend to each old directory path.
        retrieval_date      date the file was retrieved from MAST, in yyyy-mm-dd format.
                            If blank, the date will be retrieved from a pre-existing
                            label, or else it will be set to the file's creation date.
        logger              pdslogger to use; None for default EasyLogger.
        reset_dates         True to reset the modification date of each file to the date
                            found in the FITS header.

    Raises:     UnidentifiedTargetError if any observation's target cannot be identified;
                then no label is written.
    """

    filepaths = get_filepaths(directories, root, match_pattern)

    if old_directories:
        old_filepaths = get_filepaths(old_directories, old_root, match_pattern)
    else:
        old_filepaths = []

    label_hst_fits_filepaths(filepaths, root,
                             old_filepaths = old_filepaths,
                             old_root = old_root,
                             retrieval_date = retrieval_date,
                             logger = logger,
                             reset_dates = reset_dates)

############################################

def label_hst_fits_filepaths(filepaths, root='', *,
                             old_filepaths = [],
                             old_root = '',
                             retrieval_date = '',
                             logger = None,
                             reset_dates = True):
    """Process a list of filepaths, returning the information needed for all of their
    PDS4 labels as a dictionary keyed by the basenames.

    Input:
        filepaths           a list of file paths.
        root                an optional directory path to prepend to each file path.
        old_filepaths       a list of file paths to old versions of these files.
        old_root            optional path to prepend to each old file path.
        retrieval_date      date the file was retrieved from MAST, in yyyy-mm-dd format.
                            If blank, the date will be inferred from the file itself.
        logger              pdslogger to use; None for default EasyLogger.
        reset_dates         True to reset the modification date of each file to the date
                            found in the FITS header.

    Raises:     UnidentifiedTargetError if any observation's target cannot be identified;
                then no label is written.
    """

    if logger is None:
        logger = pdslogger.EasyLogger()
        logger.set_format(blanklines=False)

    TEMPLATE = PdsTemplate(TEMPLATE_PATH)
    PdsTemplate.set_logger(logger)

    # Find a common root if one was not provided
    # This is not strictly necessary but creates cleaner logs by suppressing the overall
    # common directory path
    if not root:
        try:
            min_filepath = min(filepaths)
            max_filepath = max(filepaths)
        except ValueError as e:
            logger.exception(e)
            raise

        for k, chars in enumerate(zip(min_filepath, max_filepath)):
            if chars[0] != chars[1]:
                break

        for j in range(k-1, -1, -1):
            if min_filepath[j] == '/':
                break

        root = min_filepath[:j+1]

    if root:
        logger.info('Root of file paths: ' + root)
        logger.replace_root(root)

    # Make sure the retrieval date, if any, is valid
    if retrieval_date:
        try:
            _ = datetime.date.fromisoformat(retrieval_date)
        except ValueError as e:
            logger.exception(e)
            raise

    # Create a mapping from basename to old filepath
    old_fullpath_vs_basename = {os.path.basename(f):os.path.join(old_root, f)
                                for f in old_filepaths}

    # Save basic info about each FITS file
    info_by_basename = {}           # info vs. basename
    associations_by_ipppssoot = {}  # association list keyed by IPPPSSOOT
    # Example: associations_by_ipppssoot['odtf010f0'] = [('odtf01e4q', 'SCIENCE'),
    #                                                    ('odtf01e5q', 'GO-WAVECAL')]
    trl_timetags_by_ipppssoot = {}  # time tag dictionary, which maps date to date-time

    prev_instrument_id = ''
    accepted_suffixes = set()
    for filepath in filepaths:

        # Ignore files that are not FITS
        if not filepath.endswith('.fits'):
            continue

        logger.info('Reading', filepath)

        fullpath = os.path.join(root, filepath)
        basename = os.path.basename(fullpath)
        ipppssoot_plus_suffix = basename.partition('.')[0]
        (ipppssoot, _, suffix) = ipppssoot_plus_suffix.partition('_')
        suffix = suffix.lower()

        # Determine the instrument
        instrument_id = suffix_info.INSTRUMENT_FROM_LETTER_CODE[basename[0]]

        if instrument_id != prev_instrument_id:
            logger.info('Instrument identified', instrument_id)
            accepted_suffixes = suffix_info.ACCEPTED_SUFFIXES[instrument_id]
            prev_instrument_id = instrument_id

        # If this suffix is not accepted, skip it
        if suffix not in accepted_suffixes:
            logger.info(f'Suffix {suffix} rejected', filepath)
            continue

        ##################################################################################
        # Initialize the dictionary of file info keyed by basename, info_by_basename.
        #
        # "basename"       : basename of FITS file.
        # "filepath"       : path to FITS file as given in input.
        # "fullpath"       : full path to FITS file, including root path.
        # "ipppssoot"      : first nine letters of basename, before first underscore.
        # "ref_ipppssoot"  : IPPPSSOOT key after possible update.
        # "suffix"         : suffix following first underscore, excluding ".fits".
        # "short_suffix"   : suffix with out its "tail", e.g., "flt_a" -> "flt".
        # "suffix_tail"    : tail of the suffix, e.g., "flt_a", "_a".
        # "retrieval_date" : the date the file was retrieved from MAST; filled in below.
        ##################################################################################

        basename_dict = {
            'basename' : basename,
            'filepath' : filepath,
            'fullpath' : fullpath,
            'ipppssoot': ipppssoot,
            'ref_ipppssoot'  : ipppssoot,
            'suffix'         : suffix,
            'short_suffix'   : suffix_info.short_suffix(suffix),
            'suffix_tail'    : suffix_info.suffix_tail(suffix),
            'collection_name': suffix_info.collection_name(suffix, instrument_id),
            'retrieval_date' : '',
            'label_version'  : LABEL_VERSION,
            'label_date'     : LABEL_DATE,
        }

        if basename in info_by_basename:
            content1 = pathlib.Path(info_by_basename[basename]['fullpath']).read_bytes()
            content2 = pathlib.Path(fullpath).read_bytes()
            new_path = fullpath + '-duplicate'
            os.rename(fullpath, new_path)
            if content1 == content2:
                logger.info('Duplicated basename, renamed', new_path)
            else:
                logger.error('Same basename, different content', new_path)
            continue

        info_by_basename[basename] = basename_dict

        ##################################################################################
        # Gather info about the prior version, if any, of this FITS file
        #
        # "previous_fullpath"   : path to previous version of FITS file, or "".
        # "version_id"          : version_id for this product as a two-integer tuple.
        # "previous_xml"        : content of old XML label as a single string.
        # "modification_history": list of modification history attributes from old label.
        # "fits_is_identical"   : True if this FITS file is identical to the old version.
        ##################################################################################

        previous_fullpath = old_fullpath_vs_basename.get(basename, '')
        if previous_fullpath:
            with open(previous_fullpath[:-5] + LABEL_SUFFIX) as f:
                xml_content = f.read()

            modification_history = [{'modification_date': date,
                                     'version_id': version,
                                     'description': unwrap_description(description)}
                                    for (date, version, description)
                                    in get_modification_history(xml_content)]
            old_version = modification_history[-1]['version_id']

            fits_is_identical = cmp_ignoring_nans(fullpath, previous_fullpath)
            if fits_is_identical:
                logger.info('Previous data is identical', filepath)
                version_id = (old_version[0], old_version[1]+1)
            else:
                logger.info('Previous data found', filepath)
                version_id = (old_version[0]+1, 0)
        else:
            version_id = (1, 0)
            xml_content = ''
            modification_history = []
            fits_is_identical = False

        # Update the dictionary
        basename_dict['previous_fullpath'   ] = previous_fullpath
        basename_dict['version_id'          ] = version_id
        basename_dict['previous_xml'        ] = xml_content
        basename_dict['modification_history'] = modification_history
        basename_dict['fits_is_identical'   ] = fits_is_identical
        basename_dict['previous_version_id' ] = old_version if previous_fullpath else None

        # Identify the retrieval date
        if retrieval_date:
            file_retrieval_date = retrieval_date
        elif fits_is_identical:
            # The same file as the previous version, retrieved when that was
            file_retrieval_date = get_label_retrieval_date(previous_fullpath, LABEL_SUFFIX)
        elif previous_fullpath:
            # A new version, retrieved when it was downloaded
            file_retrieval_date = ''
        else:
            # Take it from a pre-existing label beside the file, if any
            file_retrieval_date = get_label_retrieval_date(fullpath, LABEL_SUFFIX)

        if not file_retrieval_date:
            # Otherwise, use the file creation date. This is a bit dangerous because the
            # pipeline can modify the creation dates of files, meaning this date might be
            # wrong if you run the pipeline on the same directory a second time.
            file_retrieval_date = get_file_creation_date(fullpath)[:10]

        basename_dict['retrieval_date'] = file_retrieval_date

        ##################################################################################
        # Read fundamental info from a few specific files
        #
        # associations_by_ipppssoot[ipppssoot] = dictionary of associated IPPPSSOOTs.
        # trl_timetags_by_ipppssoot[ipppssoot] = dictionary mapping dates to date-times.
        ##################################################################################

        # Open the FITS file
        try:
            hdulist = pyfits.open(fullpath)
        except OSError as e:
            logger.error(str(e) + fullpath)
            continue

        # If this is an association file, read its contents for the IPPPSSOOT
        if suffix == 'asn':
            logger.info('Reading associations', filepath)
            associations = read_associations(hdulist, basename)
            associations_by_ipppssoot.update(associations)

        # If this is a TRL or PDQ file, get the dictionary of date-times vs. date
        if suffix in {'trl', 'pdq'}:
            logger.info('Reading dates', filepath)
            timetag_dict = get_trl_timetags(hdulist[1], filepath, logger)
            if ipppssoot in trl_timetags_by_ipppssoot:
                merge_trl_timetags(trl_timetags_by_ipppssoot[ipppssoot], timetag_dict)
            else:
                trl_timetags_by_ipppssoot[ipppssoot] = timetag_dict

        ##################################################################################
        # Read structure and content info from this file
        #
        # "hdu_dictionaries": a list of dictionaries describing the content of each HDU.
        # "internal_date"   : the internal date, if any, from the first FITS header.
        # "has_nans"        : True if any data array in the file contains NaN.
        # "hdus_with_nans"  : List of HDU indices in which the data array contains NaN.
        # "expnames"        : set of the exposures (EXPNAMEs) whose data are in this file.
        ##################################################################################

        # Gather the HDU structure info
        hdu_dictionaries = []
        for k, hdu in enumerate(hdulist):
            try:
                hdu_dictionaries.append(fill_hdu_dictionary(hdu, k, instrument_id,
                                                            filepath, logger,
                                                            hdulist[0].header))
            except (ValueError, TypeError) as e:
                logger.error('Irrecoverable error reading FITS file', filepath)
                logger.exception(e)
                break

        # Fix known errors
        repair_hdu_dictionaries(hdu_dictionaries, filepath, logger)

        # Update the dictionary
        basename_dict['hdu_dictionaries'] = hdu_dictionaries
        basename_dict['internal_date'   ] = get_header_date(hdulist)
        basename_dict['hdus_with_nans'  ] = get_nan_hdus(hdulist)
        basename_dict['has_nans'        ] = bool(basename_dict['hdus_with_nans'])
        basename_dict['expnames'        ] = {str(hdu.header.get('EXPNAME', '')).strip()
                                             .lower() for hdu in hdulist} - {''}

        hdulist.close()

    ######################################################################################
    # Define an alternative way to access the basename dictionaries:
    #   info_by_ipppssoot[ipppssoot][suffix] = basename_dict[basename]
    ######################################################################################

    info_by_ipppssoot = defaultdict(dict)
    for basename, basename_dict in info_by_basename.items():
        ipppssoot = basename_dict['ipppssoot']
        suffix = basename_dict['suffix']
        info_by_ipppssoot[ipppssoot][suffix] = basename_dict

    ######################################################################################
    # Report any old file path that isn't in the new retrieval, but should be
    ######################################################################################

    for basename in old_fullpath_vs_basename:
        ipppssoot_plus_suffix = basename.rpartition('.')[0]
        (ipppssoot, _, suffix) = ipppssoot_plus_suffix.partition('_')
        if ipppssoot in info_by_ipppssoot:
            if suffix not in info_by_ipppssoot[ipppssoot]:
                logger.error(f'Old filename {basename} is missing from new retrieval',
                             old_fullpath_vs_basename[basename])

    ######################################################################################
    # Annoyingly, some files match only by IPPPSSOO, not by IPPPSSOOT. Specifically, for
    # files such as jif, jit, cmh, cmi, and cmj, the character before the underscore is
    # "j". Some details are here:
    #   https://archive.stsci.edu/hlsp/ipppssoot.html
    # where the options for the final character are "b", "m", "n", "o", "p", "q", "r",
    # "s", are "t". (No mention of "j".)
    ######################################################################################

    # Organize IPPPSSOOTS by IPPPSSOO
    ipppssoots_from_ipppssoo = defaultdict(list)
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        if ipppssoot[-1].isnumeric():       # ignore associated files ending in a digit
            continue

        ipppssoots_from_ipppssoo[ipppssoot[:-1]].append(ipppssoot)

    # Also include the IPPPSSOOTs from the associations
    for associations in associations_by_ipppssoot.values():
        for association in associations:
            ipppssoot = association[0]
            ipppssoots_from_ipppssoo[ipppssoot[:-1]].append(ipppssoot)

    # For each IPPPSSOO...
    for ipppssoo, ipppssoots in ipppssoots_from_ipppssoo.items():

        # If there's only one transmission character, there's nothing to do
        if len(ipppssoots) == 1:
            continue

        # Identify standard and non-standard transmission characters
        tails = {ipppssoot[-1] for ipppssoot in ipppssoots}
        standard_tails = STANDARD_TRANSMISSION_TAILS & tails
        nonstandard_tails = tails - standard_tails

        standard_tails = list(standard_tails)
        standard_tails.sort()

        nonstandard_tails = list(nonstandard_tails)
        nonstandard_tails.sort()

        # Select the reference transmission character, favoring standard values
        tails = standard_tails + nonstandard_tails
        reference_tail = tails[0]

        # Log an error if something happened that we don't understand
        if len(standard_tails) == 0:
            logger.error('No standard transmission characters found for ' +
                         f'"{ipppssoo}": {nonstandard_tails}')
        elif len(standard_tails) > 1:
            logger.warn('Multiple standard transmission characters found for ' +
                        f'"{ipppssoo}": {standard_tails}')

            # Better to select the most common IPPPSSOOT
            tuples = []
            for tail in standard_tails:
                files_with_ipppssoot = len(info_by_ipppssoot[ipppssoo + tail])
                tuples.append((-files_with_ipppssoot, tail))

            tuples.sort()
            reference_tail = tuples[0][1]

        # Move each file under the reference IPPPSSOOT
        reference_ipppssoot = ipppssoo + reference_tail
        reference_dict = info_by_ipppssoot[reference_ipppssoot]
        for tail in tails:
            if tail == reference_tail:
                continue

            ipppssoot = ipppssoo + tail
            for suffix, basename_dict in info_by_ipppssoot[ipppssoot].items():
                if suffix in reference_dict:
                    logger.error('Duplicated files with the same IPPPSSOO and suffix [1]',
                                 reference_dict[suffix]['filepath'])
                    logger.error('Duplicated files with the same IPPPSSOO and suffix [2]',
                                 basename_dict['filepath'])
                    continue

                basename_dict['ref_ipppssoot'] = reference_ipppssoot
                reference_dict[suffix] = basename_dict
                logger.info('Moved to standardized IPPPSSOOT ' + reference_ipppssoot,
                            basename_dict['filepath'])

            del info_by_ipppssoot[ipppssoot]

            # Move association info if necessary
            if ipppssoot in associations_by_ipppssoot:
                associates = associations_by_ipppssoot[ipppssoot]
                if reference_ipppssoot in associations_by_ipppssoot:
                    associations_by_ipppssoot[reference_ipppssoot] += associates
                else:
                    associations_by_ipppssoot[reference_ipppssoot] = associates
                del associations_by_ipppssoot[ipppssoot]

            # Move time tag info if necessary
            if ipppssoot in trl_timetags_by_ipppssoot:
                trl_dict = trl_timetags_by_ipppssoot[ipppssoot]
                if reference_ipppssoot in trl_timetags_by_ipppssoot:
                    trl_dict.update(trl_timetags_by_ipppssoot[reference_ipppssoot])
                trl_timetags_by_ipppssoot[reference_ipppssoot] = trl_dict
                del trl_timetags_by_ipppssoot[ipppssoot]

    ######################################################################################
    # On rare occasions involving programs with multiple instruments, the IPPPSSOOT of an
    # "_asn" file can end in "0" but all the other files end in another digit.
    ######################################################################################

    solo_ipppssoots = []
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():

        suffixes = set(ipppssoot_dict.keys())
        if suffixes != {'asn'}:
            continue

        # This IPPPSSOOT only has an ASN file
        matches_found = 0
        for k in range(0, 10):
            alt_ipppssoot = ipppssoot[:-1] + str(k)
            if alt_ipppssoot == ipppssoot:
                continue
            if alt_ipppssoot not in info_by_ipppssoot:
                continue
            if 'asn' in info_by_ipppssoot[alt_ipppssoot]:
                continue

            # Move the info to the correctly-numbered IPPPSSOOT
            info_by_ipppssoot[alt_ipppssoot]['asn'] = ipppssoot_dict['asn']
            ipppssoot_dict['asn']['ref_ipppssoot'] = alt_ipppssoot

            logger.info('Moved to standardized IPPPSSOOT ' + alt_ipppssoot,
                        ipppssoot + '_asn.fits')
            matches_found += 1

        if matches_found > 0:
            solo_ipppssoots.append(ipppssoot)
        if matches_found > 1:
            logger.info('File used by multiple IPPPSSOOTs', ipppssoot + '_asn.fits')

    for ipppssoot in solo_ipppssoots:
        del info_by_ipppssoot[ipppssoot]

    # Moving files above can create an empty entry for an associate that has no files
    # of its own; remove it, so that the associate is missing like any other.
    remove_empty_ipppssoots(info_by_ipppssoot)

    ######################################################################################
    # Insert IPPPSSOOT-wide information into `info_by_ipppssoot`:
    # "ipppssoot"         : IPPPSSOOT.
    # "parent"            : IPPPSSOOT ending in digit if this is CR-SPLIT; otherwise, an
    #                       empty string.
    # "parents"           : list of parent IPPPSSOOTs, for cases in which a file (such as
    #                       a calibration exposure) is associated with multiple other
    #                       files.
    # "associates"        : list of tuples (associated ipppssoot, memtype) for this
    #                       IPPPSSOOT if the associated IPPPSSOOT was found.
    # "missing_associates": list of tuples (associated ipppssoot, memtype) for this
    #                       IPPPSSOOT if the associated IPPPSSOOT was _not_ found.
    # "timetags"          : dictionary mapping date to date-time, from TRL or PDQ file.
    # "all_suffixes"      : all the suffix keys as a set.
    # "merged_suffixes"   : all the suffix keys, including those of associates.
    ######################################################################################

    # Make sure we will have these items defined for every IPPPSSOOT
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        all_suffixes = set(ipppssoot_dict.keys())
        ipppssoot_dict['ipppssoot'] = ipppssoot
        ipppssoot_dict['parent'] = ''
        ipppssoot_dict['parents'] = []
        ipppssoot_dict['associates'] = []
        ipppssoot_dict['missing_associates'] = []
        ipppssoot_dict['timetags'] = trl_timetags_by_ipppssoot.get(ipppssoot, {})
        ipppssoot_dict['all_suffixes'] = all_suffixes

    # Insert the associations list from the ASN file
    for ipppssoot, associations in associations_by_ipppssoot.items():
        ipppssoot_dict = info_by_ipppssoot[ipppssoot]

        validated_associates = []
        missing_associates = []
        for (associate, memtype) in associations:
            if associate in info_by_ipppssoot:
                associate_dict = info_by_ipppssoot[associate]
                validated_associates.append((associate, memtype))
                logger.info(f'Associate "{memtype}" found for ' + ipppssoot, associate)
                associate_dict['parent'] = ipppssoot
                associate_dict['parents'].append(ipppssoot)

                # Merge the time tags if necessary
                if associate_dict['timetags']:
                    trl_dict = associate_dict['timetags'].copy()
                    trl_dict.update(ipppssoot_dict['timetags'])
                    ipppssoot_dict['timetags'] = trl_dict

            else:
                # Warn if an associated file is missing
                missing_associates.append((associate, memtype))
                if associate in stored_exposures(ipppssoot_dict):
                    logger.info(f'Associate stored in the files of {ipppssoot}',
                                associate)
                else:
                    logger.warn('Missing associate for ' + ipppssoot, associate)

        ipppssoot_dict['associates'] = validated_associates
        ipppssoot_dict['missing_associates'] = missing_associates

    # Fill in the merged suffixes
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        suffixes = ipppssoot_dict['all_suffixes'].copy()
        for (associate, memtype) in ipppssoot_dict['associates']:
            if associate in info_by_ipppssoot:
                suffixes |= info_by_ipppssoot[associate]['all_suffixes']
        ipppssoot_dict['merged_suffixes'] = suffixes

    # Warn about missing time tags
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        if ipppssoot_dict['parent']:
            continue
        if not ipppssoot_dict['timetags']:
            logger.info(f'Missing trl timetags for {ipppssoot}')

    ######################################################################################
    # Identify the SPT/SHM/SHF file for each IPPPSSOOT.
    #
    # "spt_suffix"  : SPT/SHM/SHF suffix.
    # "spt_fullpath": Full path to the SPT file.
    ######################################################################################

    # Identify all the SPT files
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        spt_suffixes = suffix_info.SPT_SUFFIXES & ipppssoot_dict['all_suffixes']
        if spt_suffixes:
            spt_suffix = spt_suffixes.pop()
            ipppssoot_dict['spt_suffix'] = spt_suffix
            basename_dict = ipppssoot_dict[spt_suffix]
            ipppssoot_dict['spt_fullpath'] = basename_dict['fullpath']

    # If an IPPPSSOOT has no SPT, use that of one of its children
    # This is OK because associates all use the same target and optical elements
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        if 'spt_suffix' in ipppssoot_dict:
            continue
        for (associate, _) in ipppssoot_dict['associates']:
            if 'spt_suffix' in info_by_ipppssoot[associate]:
                ipppssoot_dict['spt_suffix'] = info_by_ipppssoot[associate]['spt_suffix']
                ipppssoot_dict['spt_fullpath'] = \
                                            info_by_ipppssoot[associate]['spt_fullpath']
                break

    # If there's still no SPT file, use the SPT file of the parent
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        if 'spt_suffix' in ipppssoot_dict:
            continue
        parents = ipppssoot_dict['parents']
        if parents and 'spt_suffix' in info_by_ipppssoot[parents[0]]:
            ipppssoot_dict['spt_suffix'] = info_by_ipppssoot[parents[0]]['spt_suffix']
            ipppssoot_dict['spt_fullpath'] = info_by_ipppssoot[parents[0]]['spt_fullpath']
        else:
            # Otherwise, there's no target
            ipppssoot_dict['spt_suffix'] = ''
            ipppssoot_dict['spt_fullpath'] = ''

    ######################################################################################
    # Identify the reference file for each IPPPSSOOT. This is the file that serves as the
    # primary source of HST dictionary values.
    #
    # "shared"             : True if this file is shared among IPPPSSOOTs.
    # "reference_suffix"   : first reference suffix.
    # "reference_suffixes" : set of all available reference suffixes.
    # "reference_dict"     : first or only basename dict of reference file.
    # "reference_dicts"    : list of all reference file dicts
    ######################################################################################

    def find_suffix_dicts(ipppssoot_dict, suffixes):
        """Return a list of reference IPPPSSOOT dicts for the given suffixes. These could
        be from an associate.
        """
        suffix_dicts = []
        for suffix in suffixes:
            if suffix in ipppssoot_dict['all_suffixes']:
                suffix_dicts.append(ipppssoot_dict[suffix])
            for associate, _ in ipppssoot_dict['associates']:
                if suffix in info_by_ipppssoot[associate]['all_suffixes']:
                    suffix_dicts.append(info_by_ipppssoot[associate][suffix])
        return suffix_dicts

    # suffix_options is a list of sets of suffix strings. The first is for the IPPPSSOOT;
    # the second is for the parent if this IPPPSSOOT has a parent. We only use a parent
    # as a reference if there are no reference suffixes found for the IPPPSSOOT itself.
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        ipppssoot_dict['shared'] = len(ipppssoot_dict['parents']) > 1
        if ipppssoot_dict['parent']:
            parent = ipppssoot_dict['parent']
            ipppssoot_dicts = [ipppssoot_dict, info_by_ipppssoot[parent]]
            suffix_options = [ipppssoot_dict['merged_suffixes'],
                              info_by_ipppssoot[parent]['all_suffixes']]
        else:
            ipppssoot_dicts = [ipppssoot_dict]
            suffix_options = [ipppssoot_dict['merged_suffixes']]

        # Search for a reference suffix among the available suffixes.
        # There are three levels of suffix precedence defined in `suffix_info`; lower
        # precedence suffixes are only used if all higher-precedence suffixes are absent.
        # `tag` is one of "Reference", "Alternative Reference", or "Second Alt Reference".
        reference_suffixes = []
        for tag, suffixes in zip(suffix_info.REF_TAGS, suffix_info.REF_SUFFIXES):
            for k, suffix_option in enumerate(suffix_options):
                reference_suffixes = list(suffixes & suffix_option)
                if reference_suffixes:
                    reference_suffixes.sort()       # make order deterministic
                    reference_dicts = find_suffix_dicts(ipppssoot_dicts[k],
                                                        reference_suffixes)
                    break
            if reference_suffixes:
                break

        # In the absence of a reference file, we're stuck
        if not reference_suffixes:
            logger.error('No reference file for ' + ipppssoot)
            raise ValueError('No reference file for ' + ipppssoot)

        # Log the reference found
        count = len(reference_dicts)
        if count > 1:
            for k, reference_dict in enumerate(reference_dicts):
                logger.info(f'Multiple {tag.lower()} files found for {ipppssoot} ' +
                            f'({k+1}/{count})', reference_dict['fullpath'])
        else:
            logger.info(f'{tag} file found for ' + ipppssoot,
                        reference_dicts[0]['fullpath'])

        ipppssoot_dict['reference_suffixes'] = reference_suffixes
        ipppssoot_dict['reference_dicts'] = reference_dicts

        # If there are multiple suitable references, just pick one
        ipppssoot_dict['reference_suffix'] = reference_suffixes[0]
        ipppssoot_dict['reference_dict'] = reference_dicts[0]

    ######################################################################################
    # Gather the metadata for each IPPPSSOOT:
    #
    # "hst_dictionary"        : HST dictionary.
    # "hst_proposal_id"       : HST proposal ID.
    # "instrument_id"         : instrument ID.
    # "instrument_name"       : full name of instrument.
    # "channel_id"            : channel ID.
    # "time_coordinates"      : tuple (start_time, stop_time)
    # "wavelength_ranges"     : list of wavelength_range values.
    # "target_identifications": list of Target_Identification tuples.
    ######################################################################################

    # Identify all reference files and generate the needed info
    target_failures = []        # (spt file path, error message) for unidentified targets
    identified_by_key = {}      # target_key -> target identifications
    failed_parallels = {}       # ipppssoot -> (spt file path, target_key)
    failed_calibrations = {}    # ipppssoot -> spt file path
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        reference_dict = ipppssoot_dict['reference_dict']

        # The reference file of an association is one of its exposures. If the
        # association has a combined product of its own (e.g., a drz), its metadata
        # come from that product's header instead; see association_product_dicts.
        product_dicts = association_product_dicts(ipppssoot_dict)
        metadata_dicts = product_dicts or ipppssoot_dict['reference_dicts']
        metadata_dict = metadata_dicts[0]

        # Fill the HST dictionary
        fullpath = metadata_dict['fullpath']
        ref_hdulist = pyfits.open(fullpath)
        spt_fullpath = ipppssoot_dict['spt_fullpath']
        if spt_fullpath:
            spt_hdulist = pyfits.open(spt_fullpath)
        else:
            spt_hdulist = ref_hdulist
        hst_dictionary = fill_hst_dictionary(ref_hdulist, spt_hdulist, fullpath, logger)

        if product_dicts:
            logger.info(f'Metadata for association {ipppssoot} from', fullpath)
            hst_dictionary['mast_observation_id'] = association_observation_id(
                                    hst_dictionary['mast_observation_id'],
                                    ref_hdulist[0].header.get('ASN_ID', ''),
                                    ipppssoot_dict['associates'])

            # A combined ACS/WFC or WFC3/UVIS image has CCDCHIP = -999, and a COS/FUV
            # spectrum combining exposures that recorded nothing may name no segment,
            # so take their detectors from the exposures they combine
            if needs_source_detector_ids(hst_dictionary):
                fullpaths = [d['fullpath'] for d in ipppssoot_dict['reference_dicts']]
                use_source_detector_ids(hst_dictionary, fullpaths, spt_hdulist)

        instrument_id = hst_dictionary['instrument_id']
        channel_id = hst_dictionary['channel_id']

        ipppssoot_dict['hst_dictionary'] = hst_dictionary
        ipppssoot_dict['hst_proposal_id'] = hst_dictionary['hst_proposal_id']
        ipppssoot_dict['instrument_id'] = instrument_id
        ipppssoot_dict['channel_id'] = channel_id
        ipppssoot_dict['instrument_name'] = suffix_info.INSTRUMENT_NAMES[instrument_id]

        # Time coordinates
        time_coordinates = get_time_coordinates(ref_hdulist, spt_hdulist, fullpath,
                                                logger)
        ipppssoot_dict['time_coordinates'] = time_coordinates[:2]
        ipppssoot_dict['time_is_actual'] = time_coordinates[2]

        if len(metadata_dicts) > 1:
            min_time = time_coordinates[0]
            max_time = time_coordinates[1]
            for alt_reference_dict in metadata_dicts:
                if alt_reference_dict is metadata_dict:
                    continue
                alt_ref_fullpath = alt_reference_dict['fullpath']
                alt_ref_hdulist = pyfits.open(alt_ref_fullpath)
                alt_time_coordinates = get_time_coordinates(alt_ref_hdulist, spt_hdulist,
                                                            alt_ref_fullpath, logger)
                alt_ref_hdulist.close()
                min_time = min(min_time, alt_time_coordinates[0])
                max_time = max(max_time, alt_time_coordinates[1])
                logger.debug(f'Time range extended for {ipppssoot}', alt_ref_fullpath)
            ipppssoot_dict['time_coordinates'] = (min_time, max_time)

        # Wavelength ranges
        try:
            ranges = wavelength_ranges(hst_dictionary['instrument_id'],
                                       hst_dictionary['detector_ids'],
                                       hst_dictionary['filter_name'])
        except (ValueError, KeyError):
            ranges = ['UNK']
            logger.error('Undetermined wavelength range for ' +
                         hst_dictionary['filter_name'], fullpath)

        ipppssoot_dict['wavelength_ranges'] = ranges

        # Target identifications; use the old identification if available
        spt_fullpath = ipppssoot_dict['spt_fullpath']
        target_ids = previous_target_identifications(reference_dict['previous_xml'])
        if not target_ids:
            try:
                target_ids = hst_target_identifications(spt_hdulist[0].header,
                                                        spt_fullpath, logger)
                logger.info('Target ' + str([rec[0] for rec in target_ids]),
                            ipppssoot_dict['spt_fullpath'])
            except (ValueError, KeyError) as e:
                message = str(e).strip('"')
                target_failures.append((spt_fullpath, message))
                if is_parallel_target(spt_hdulist[0].header):
                    failed_parallels[ipppssoot] = (spt_fullpath,
                                                   target_key(spt_hdulist[0].header))
                    logger.info(message, spt_fullpath)
                elif is_calibration_target(spt_hdulist[0].header):
                    failed_calibrations[ipppssoot] = spt_fullpath
                    logger.info(message, spt_fullpath)
                else:
                    logger.error(message, spt_fullpath)
            except Exception as e:
                logger.exception(e)
                target_failures.append((spt_fullpath, f'{type(e).__name__}: {e}'))

        if target_ids:
            identified_by_key.setdefault(target_key(spt_hdulist[0].header), target_ids)
        ipppssoot_dict['target_identifications'] = target_ids

        if ref_hdulist:
            ref_hdulist.close()
        spt_hdulist.close()

    # A parallel exposure (TARGNAME "ANY") whose target is unknown takes the targets of
    # an exposure of the same target and orbit, and a calibration lamp exposure (TARGNAME
    # "WAVE") those of the visit, if all its other exposures share them
    resolved = parallel_target_identifications(failed_parallels, identified_by_key,
                                               logger)
    resolved.update(calibration_target_identifications(failed_calibrations,
                                                       identified_by_key, logger))
    deferred_paths = {ipppssoot: path
                      for (ipppssoot, (path, _)) in failed_parallels.items()}
    deferred_paths.update(failed_calibrations)
    for (ipppssoot, target_ids) in resolved.items():
        info_by_ipppssoot[ipppssoot]['target_identifications'] = target_ids
    resolved_paths = {deferred_paths[ipppssoot] for ipppssoot in resolved}
    target_failures = [f for f in target_failures if f[0] not in resolved_paths]
    for (spt_fullpath, message) in target_failures:
        if spt_fullpath in deferred_paths.values():
            logger.error(message, spt_fullpath)

    # A label must name its target, so write no label at all if any target is unknown
    if target_failures:
        raise UnidentifiedTargetError(target_failures)

    ######################################################################################
    # For each basename, fill in some basics from the IPPPSSOOT dictionary
    #
    # "hst_dictionary"        : HST dictionary.
    # "instrument_id"         : instrument ID.
    # "instrument_name"       : full name of instrument.
    # "channel_id"            : channel ID.
    # "time_coordinates"      : tuple (start_time, stop_time)
    # "wavelength_ranges"     : list of wavelength_range values.
    # "target_identifications": list of Target_Identification tuples.
    #
    # Also, fill in some suffix-based info:
    #
    # "processing_level": processing_level ("Raw", "Calibrated", etc.)
    # "collection_title": collection_title
    # "browse_lids"     : LIDs of the previews of this product (from MAST or picmaker).
    # "collection_lid"  : LID for this collection.
    # "product_lid"     : LID for this product.
    # "product_lidvid"  : LIDVID for this product.
    ######################################################################################

    for basename, basename_dict in info_by_basename.items():
        ipppssoot = basename_dict['ref_ipppssoot']
        ipppssoot_dict = info_by_ipppssoot[ipppssoot]
        for key in ('hst_dictionary', 'instrument_id', 'instrument_name', 'channel_id',
                    'time_coordinates', 'wavelength_ranges', 'target_identifications'):
            basename_dict[key] = ipppssoot_dict[key]

        # Override the time coordinates for EPC files
        if basename.endswith('_epc.fits'):
            basename_dict['time_coordinates'] = get_bintable_time_coordinates(
                                                            basename_dict['fullpath'],
                                                            logger)
            basename_dict['time_is_actual'] = True

        suffix = basename_dict['suffix']
        instrument_id = basename_dict['instrument_id']
        channel_id = basename_dict['channel_id']
        processing_level = suffix_info.get_processing_level(suffix, instrument_id,
                                                            channel_id)
        collection_title_fmt = suffix_info.get_collection_title_fmt(suffix, instrument_id,
                                                                    channel_id)

        hst_dictionary = basename_dict['hst_dictionary']
        basename_dict['plate_scale_nil_reason'] = suffix_info.plate_scale_nil_reason(
                                                                        instrument_id)

        ic = instrument_id + ('/' + channel_id if channel_id != instrument_id else '')
        icp_dict = {'I': instrument_id, 'IC': ic, 'P': hst_dictionary['hst_proposal_id']}
        collection_title = collection_title_fmt.format(**icp_dict)

        basename_dict['processing_level'] = processing_level
        basename_dict['collection_title'] = collection_title

        collection_lid = ('urn:nasa:pds:hst_' +
                          str(hst_dictionary['hst_proposal_id']).zfill(5) +
                          ':' + basename_dict['collection_name'])
        # Product ID is the IPPPSSOOT plus the tail of an extended suffix (e.g., "1" for
        # "x1dsum1"), matching the collection inventory.
        product_lid = (collection_lid + ':' +
                       suffix_info.product_id(basename_dict['ipppssoot'],
                                              basename_dict['suffix']))
        basename_dict['collection_lid'] = collection_lid
        basename_dict['product_lid'] = product_lid

        version_id = basename_dict['version_id']
        basename_dict['product_lidvid'] = (product_lid + '::' +
                                           str(version_id[0]) + '.' + str(version_id[1]))

        basename_dict['browse_lids'] = get_browse_lids(basename_dict, logger)

    ######################################################################################
    # Identify the associated Internal_Reference files for each basename.
    #
    # "reference_list": set of keys (ipppssoot, suffix) that will appear in this product's
    #                   Reference_List.
    # "prior_pairs"   : set of keys (ipppssoot, suffix) whose time tags must be same as or
    #                   earlier than this file.
    ######################################################################################

    # Make sure every dictionary will have these items
    for basename, basename_dict in info_by_basename.items():
        basename_dict['reference_list'] = set()
        basename_dict['prior_pairs'] = set()

    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        instrument_id = ipppssoot_dict['instrument_id']

        # Create a set of tuples (ipppssoot, suffix)
        ipppssoot_suffixes = ipppssoot_dict['all_suffixes']
        pairs = {(ipppssoot, suffix) for suffix in ipppssoot_suffixes}

        # Add to the set the (ipppssoot, suffix) pairs for every associate
        for (associate, memtype) in ipppssoot_dict['associates']:
            suffixes = info_by_ipppssoot[associate]['all_suffixes']
            pairs |= {(associate, suffix) for suffix in suffixes}

        # Organize these pairs by suffix
        pairs_by_suffix = defaultdict(set)
        for pair in pairs:
            pairs_by_suffix[pair[1]].add(pair)

        all_suffixes = set(pairs_by_suffix.keys())
        reference_suffixes = ipppssoot_dict['reference_suffixes']

        # The reference files for this IPPPSSOOT must be older than any other
        # observational file with the same IPPPSSOOT.
        for suffix in reference_suffixes:
            for pair in pairs:
                if (pair[0] == ipppssoot and pair[1] not in reference_suffixes
                        and suffix_info.is_observational(pair[1], instrument_id)):
                    ipppssoot_dict[pair[1]]['prior_pairs'] |= pairs_by_suffix[suffix]

        # The TRL and PDQ files are newer than all of the observational files except raw
        for suffix in {'trl', 'pdq'} & ipppssoot_suffixes:
            derived = {p for p in pairs
                       if suffix_info.get_processing_level(p[1], instrument_id)
                          not in ('Raw', 'Ancillary')}
            ipppssoot_dict[suffix]['prior_pairs'] |= derived

        # Every ASN file must be newer than the ipppssoot and all associates.
        if 'asn' in ipppssoot_dict:
            reference_pairs = {p for p in pairs if p[1] in reference_suffixes}
            ipppssoot_dict['asn']['prior_pairs'] |= reference_pairs

        # Insert the prior suffixes from SUFFIX_INFO
        for suffix in ipppssoot_suffixes:
            # Limit to suffixes that actually exist. Don't use "&=", which would alter
            # the set in SUFFIX_INFO for every later IPPPSSOOT.
            prior_suffixes = (suffix_info.get_prior_suffixes(suffix, instrument_id)
                              & all_suffixes)
            prior_pairs = {p for p in pairs if p[1] in prior_suffixes}
            ipppssoot_dict[suffix]['reference_list'] |= prior_pairs
            ipppssoot_dict[suffix]['prior_pairs'] |= prior_pairs

        # The Reference_List for this IPPPSSOOT's reference files include every other file
        for suffix in reference_suffixes:
            if suffix in ipppssoot_dict['all_suffixes']:
                ipppssoot_dict[suffix]['reference_list'] |= pairs
            else:
                parent = ipppssoot_dict['parent']
                if parent and suffix in info_by_ipppssoot[parent]:
                    info_by_ipppssoot[parent][suffix]['reference_list'] |= pairs

        # An association's own combined products refer to all of its own files (asn,
        # jif, jit, spt, trl, ...); their prior suffixes already link them to the
        # exposures they combine.
        own_pairs = {(ipppssoot, suffix) for suffix in ipppssoot_suffixes}
        for product_dict in association_product_dicts(ipppssoot_dict):
            product_dict['reference_list'] |= own_pairs

    # Finalize the reference list
    for basename, basename_dict in info_by_basename.items():

        # Remove self
        me = (basename_dict['ref_ipppssoot'], basename_dict['suffix'])
        basename_dict['reference_list'] -= {me}

        # Remove files with the same short_suffix; they don't need to reference each other
        short_suffix = basename_dict['short_suffix']
        excluded = {pair for pair in basename_dict['reference_list']
                    if pair[1].startswith(short_suffix)}
        basename_dict['reference_list'] -= excluded

    # Make each Reference_List bi-directional
    for basename, basename_dict in info_by_basename.items():
        me = (basename_dict['ref_ipppssoot'], basename_dict['suffix'])
        for (target_ipppssoot, suffix) in basename_dict['reference_list']:
            target_dict = info_by_ipppssoot[target_ipppssoot][suffix]
            target_dict['reference_list'].add(me)

    ######################################################################################
    # "reference_basenames": sorted list of reference basenames
    # "prior_basenames"    : set of prior basenames
    ######################################################################################

    # Convert each reference_list to a sorted list of basenames
    for basename, basename_dict in info_by_basename.items():
        reference_basenames = []
        for (ipppssoot, suffix) in basename_dict['reference_list']:
            basename = info_by_ipppssoot[ipppssoot][suffix]['basename']
            reference_basenames.append(basename)
        reference_basenames.sort()
        basename_dict['reference_basenames'] = reference_basenames

        prior_basenames = set()
        for (ipppssoot, suffix) in basename_dict['prior_pairs']:
            basename = info_by_ipppssoot[ipppssoot][suffix]['basename']
            prior_basenames.add(basename)
        basename_dict['prior_basenames'] = prior_basenames

    ######################################################################################
    # Fill in each modification date for each basename; make sure it is later than its
    # internal date and also later than the modification date of any of its priors.
    #
    # "modification_date": best guess at a modification date in "yyyy-mm-ddThh:mm:ss"
    #                      format.
    ######################################################################################

    # Fill in each modification date; make sure it is no earlier than its internal date
    # and also later than the modification date of any of its priors.
    for basename, basename_dict in info_by_basename.items():
        fill_modification_date(basename_dict, info_by_ipppssoot, logger)

    # Update the modification dates on the files if necessary
    if reset_dates:
        for basename, basename_dict in info_by_basename.items():
            modification_date = basename_dict['modification_date']
            if modification_date != '0000':     # year zero means date is unknown
                fullpath = basename_dict['fullpath']
                set_file_timestamp(fullpath, modification_date)
                logger.info('Modification date set to ' + modification_date, fullpath)

    ######################################################################################
    # Fill in the description fields for all data objects, i.e.,
    #   info_by_basename[basename]["hdu_dictionaries"][k]["data"]["description"]
    #
    # Also, fill in the product tile for each basename,
    #   info_by_basename[basename]["product_title"] = product_title
    #
    # If DEBUG_DESCRIPTIONS is True, the text of descriptions will be written into the
    # log, file by file, as a series of DEBUG messages. Otherwise, a sorted list of
    # unique descriptions is written to the log as DEBUG messages.
    ######################################################################################

    descriptions = set()
    for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
        for suffix in ipppssoot_dict['all_suffixes']:
            descriptions |= fill_hdu_data_descriptions(ipppssoot, suffix,
                                                       info_by_ipppssoot,
                                                       DEBUG_DESCRIPTIONS, logger)

    if not DEBUG_DESCRIPTIONS:
        shortened = set()
        for desc in descriptions:
            if '(' in desc:
                before = desc.partition('(')[0]
                after = desc.partition(')')[2]
                desc = before + '(...)' + after
            shortened.add(desc)
        shortened = list(shortened)
        shortened.sort()
        logger.debug('Descriptions:\n    ' + '\n    '.join(shortened))

    ######################################################################################
    # Keep the previous version of each label whose FITS file is identical and whose
    # content, apart from its version numbers and Modification_History, is unchanged.
    #
    # "label_is_unchanged": True to write the previous label again, unaltered.
    ######################################################################################

    for basename, basename_dict in info_by_basename.items():
        ref_ipppssoot = basename_dict['ref_ipppssoot']
        basename_dict['ipppssoot_dict'] = info_by_ipppssoot[ref_ipppssoot]
        basename_dict['by_basename'] = info_by_basename
        basename_dict['label_path'] = basename_dict['fullpath'].replace('.fits',
                                                                        LABEL_SUFFIX)
        basename_dict['label_is_unchanged'] = False
        if basename_dict['fits_is_identical']:
            content = TEMPLATE.generate(basename_dict, basename_dict['label_path'])
            if label_bodies_match(content, basename_dict['previous_xml']):
                basename_dict['label_is_unchanged'] = True

    # Restore the versions of the unchanged products, and redo the descriptions, which
    # cite other products by LIDVID
    unchanged = [d for d in info_by_basename.values() if d['label_is_unchanged']]
    for basename_dict in unchanged:
        version_id = basename_dict['previous_version_id']
        basename_dict['version_id'] = version_id
        basename_dict['product_lidvid'] = (basename_dict['product_lid'] + '::' +
                                           str(version_id[0]) + '.' + str(version_id[1]))
    if unchanged:
        logger.info(f'{len(unchanged)} labels unchanged from their previous versions')
        for ipppssoot, ipppssoot_dict in info_by_ipppssoot.items():
            for suffix in ipppssoot_dict['all_suffixes']:
                fill_hdu_data_descriptions(ipppssoot, suffix, info_by_ipppssoot, False,
                                           pdslogger.NullLogger())

    ######################################################################################
    # Write the new labels
    ######################################################################################

    for basename, basename_dict in info_by_basename.items():
        label_path = basename_dict['label_path']
        if basename_dict['label_is_unchanged']:
            with open(label_path, 'w') as f:
                f.write(basename_dict['previous_xml'])
        else:
            if basename_dict['previous_version_id']:
                logger.info('New version ' + '.'.join(str(v) for v in
                                                      basename_dict['version_id']),
                            label_path)
            TEMPLATE.write(basename_dict, label_path)

##########################################################################################

# TARGNAME of an exposure taken in parallel with another, which names no target of its own
PARALLEL_TARGNAMES = {'ANY'}

# A TARG_ID that names a target of the program, e.g., "10514_3"
TARG_ID_REGEX = re.compile(r'\d+_\w+')

def is_parallel_target(spt_header):
    """True if an SPT header describes an exposure taken in parallel with another, such
    as the ACS/WFC images taken alongside HRC images of a Kuiper belt object; its
    TARGNAME, "ANY", names no target.

    Input:
        spt_header      the SPT header, an astropy.io.fits.Header or a dictionary.

    Returns:            True if the TARGNAME is one of PARALLEL_TARGNAMES.
    """
    return str(spt_header.get('TARGNAME', '')).strip().upper() in PARALLEL_TARGNAMES

def target_key(spt_header):
    """The target and orbit an SPT header describes: its TARG_ID and its MT_LV1_* moving
    target keywords. A parallel exposure of the same target shares both.

    Input:
        spt_header      the SPT header, an astropy.io.fits.Header or a dictionary.

    Returns:            a tuple (TARG_ID, tuple of the MT_LV1_* values in key order).
    """
    targ_id = str(spt_header.get('TARG_ID', '')).strip()
    keys = sorted(k for k in spt_header.keys() if str(k).upper().startswith('MT_LV1_'))
    return (targ_id, tuple(str(spt_header[k]).strip() for k in keys))

def parallel_target_identifications(failed_parallels, identified_by_key, logger=None):
    """Identify the targets of parallel exposures (see is_parallel_target) from those of
    other exposures in the same visit with the same TARG_ID and moving target keywords.

    Input:
        failed_parallels    a dictionary ipppssoot -> (SPT file path, target_key) of the
                            parallel exposures whose targets could not be identified.
        identified_by_key   a dictionary target_key -> list of Target_Identification
                            tuples of the exposures whose targets were identified.
        logger              pdslogger to use; None for default EasyLogger.

    Returns:                a dictionary ipppssoot -> list of Target_Identification
                            tuples, for the parallel exposures resolved this way.
    """
    logger = logger or pdslogger.EasyLogger()
    resolved = {}
    for (ipppssoot, (spt_fullpath, key)) in failed_parallels.items():
        if not TARG_ID_REGEX.fullmatch(key[0]) or key not in identified_by_key:
            continue
        resolved[ipppssoot] = identified_by_key[key]
        logger.info(f'Parallel exposure takes the targets of TARG_ID {key[0]}: '
                    + str([rec[0] for rec in resolved[ipppssoot]]), spt_fullpath)
    return resolved

# TARGNAME of an internal calibration exposure, such as a COS wavelength calibration lamp
# exposure taken apart from its science exposures (17780's lfee01fgq), which observes no
# target; its TARG_ID is blank and its RA and Dec are zero
CALIBRATION_TARGNAMES = {'WAVE'}

def is_calibration_target(spt_header):
    """True if an SPT header describes an internal calibration exposure, such as a
    wavelength calibration lamp exposure, which observes no target; its TARGNAME is
    "WAVE".

    Input:
        spt_header      the SPT header, an astropy.io.fits.Header or a dictionary.

    Returns:            True if the TARGNAME is one of CALIBRATION_TARGNAMES.
    """
    return str(spt_header.get('TARGNAME', '')).strip().upper() in CALIBRATION_TARGNAMES

def calibration_target_identifications(failed_calibrations, identified_by_key,
                                       logger=None):
    """Identify the targets of internal calibration exposures (see
    is_calibration_target) as those of the other exposures in the visit, if they all have
    the same targets. A wavelength calibration taken between the exposures of a target
    belongs to that target's observation.

    Input:
        failed_calibrations a dictionary ipppssoot -> SPT file path of the calibration
                            exposures whose targets could not be identified.
        identified_by_key   a dictionary target_key -> list of Target_Identification
                            tuples of the exposures whose targets were identified.
        logger              pdslogger to use; None for default EasyLogger.

    Returns:                a dictionary ipppssoot -> list of Target_Identification
                            tuples, for the calibration exposures resolved this way;
                            empty if the visit's other exposures have different targets
                            or none.
    """
    logger = logger or pdslogger.EasyLogger()
    target_ids_by_lids = {}
    for target_ids in identified_by_key.values():
        target_ids_by_lids.setdefault(tuple(rec[4] for rec in target_ids), target_ids)
    if len(target_ids_by_lids) != 1:
        return {}

    (target_ids,) = target_ids_by_lids.values()
    resolved = {}
    for (ipppssoot, spt_fullpath) in failed_calibrations.items():
        resolved[ipppssoot] = target_ids
        logger.info('Calibration exposure takes the targets of its visit: '
                    + str([rec[0] for rec in target_ids]), spt_fullpath)
    return resolved

class UnidentifiedTargetError(ValueError):
    """Raised by label_hst_fits_filepaths when the target of one or more observations
    cannot be identified. No label is written, because PDS4 requires every observational
    product to identify its target and the context product it refers to. The fix is an
    entry for the target in rms-hst-targets' _HST_PROGRAM_OVERRIDES, or, for a program
    that is not planetary at all, its exclusion when MAST is queried.

    Input:
        failures    a list of tuples (path of the SPT file, error message).
    """

    def __init__(self, failures):
        self.failures = failures
        files = ', '.join(os.path.basename(path) for (path, _) in failures)
        super().__init__(f'Target not identified for {len(failures)} observation'
                         f'{"" if len(failures) == 1 else "s"}; no labels written: '
                         + files)


def previous_target_identifications(xml_content):
    """The Target_Identifications of a previous label, as target identification tuples,
    or an empty list if there is no previous label or any of its targets is unidentified,
    i.e., it has the name "UNK" or no LID. Labels written before an unidentified target
    stopped labeling have such placeholders; they must be identified again, not copied.

    Input:
        xml_content    the content of the previous label; '' or None if there is none.

    Returns:    a list of tuples (name, alt_designations, type, description, lid).
    """
    if not xml_content:
        return []

    target_ids = [(info['name'], info['alternate_designations'], info['type'],
                   [line.strip() for line in info['description'].splitlines()
                    if line.strip()],
                   'urn:nasa:pds:context:target:' + info['lid'])
                  for info in get_target_identifications(xml_content)]
    for (name, _, _, _, lid) in target_ids:
        if name == 'UNK' or lid.rpartition(':')[2] in ('', 'UNK'):
            return []

    return target_ids


# The channels whose combined images (e.g., drz) don't identify their chips
CCDCHIP_CHANNELS = {('ACS', 'WFC'), ('WFC3', 'UVIS')}

# Parts of a label that differ between versions without any change to its content
_MODIFICATION_HISTORY = re.compile(r'<Modification_History>.*</Modification_History>',
                                   re.S)
_VERSION_ID = re.compile(r'<version_id>[^<]*</version_id>')
_LIDVID_VERSION = re.compile(r'::\d+\.\d+')
_XML_COMMENT = re.compile(r'<!--.*?-->', re.S)

def label_bodies_match(label1, label2):
    """True if two versions of a product label have the same content, apart from their
    XML comments (e.g., the labeling software's version), version numbers (their own and
    those of the LIDVIDs they cite), and Modification_History.

    Input:
        label1, label2  the text of the labels.
    """
    def body(label):
        for pattern in (_MODIFICATION_HISTORY, _XML_COMMENT, _VERSION_ID):
            label = pattern.sub('', label)
        return _LIDVID_VERSION.sub('::', label)
    return body(label1) == body(label2)

def unwrap_description(text):
    """Return the text of a Modification_Detail description from a label, with each
    paragraph on one line and paragraphs separated by blank lines, ready for $WRAP.

    Input:
        text    the description, as written in the label.
    """
    paragraphs = re.split(r'\n\s*\n', text.strip())
    return '\n\n'.join(' '.join(line.strip() for line in paragraph.splitlines())
                         for paragraph in paragraphs)

def remove_empty_ipppssoots(info_by_ipppssoot):
    """Remove the IPPPSSOOTs that have no files.

    Input:
        info_by_ipppssoot   the labeler's dictionary of IPPPSSOOTs, each mapping
                            suffixes to basename dicts; altered in place.
    """
    for ipppssoot in [ipppssoot for (ipppssoot, ipppssoot_dict)
                      in info_by_ipppssoot.items() if not ipppssoot_dict]:
        del info_by_ipppssoot[ipppssoot]

def stored_exposures(ipppssoot_dict):
    """Return the exposures stored inside a STIS association's own files.

    STIS keeps the exposures of an association as extensions of its files, e.g., the
    science exposure in its _raw and _tag files and the wavecals in its _wav file, each
    extension naming its exposure with EXPNAME. These exposures have no files of their
    own.

    Input:
        ipppssoot_dict  the dictionary of the association's IPPPSSOOT, containing
                        "ipppssoot", "all_suffixes", and a basename dict per suffix.

    Returns:    the set of lower-case EXPNAMEs; empty for other instruments.
    """
    ipppssoot = ipppssoot_dict['ipppssoot']
    if suffix_info.INSTRUMENT_FROM_LETTER_CODE[ipppssoot[0]] != 'STIS':
        return set()
    expnames = set()
    for suffix in ipppssoot_dict['all_suffixes']:
        expnames |= ipppssoot_dict[suffix].get('expnames', set())
    return expnames

def association_observation_id(rootname, asn_id, associates):
    """Return the mast_observation_id of an association's combined product.

    This is the product's ROOTNAME, except that COS writes the ROOTNAME of one of the
    exposures into its x1dsum files (e.g., "lbg501eaq" in lbg501010_x1dsum.fits); then
    it is the ASN_ID.

    Inputs:
        rootname    the lower-case ROOTNAME of the product.
        asn_id      the product's ASN_ID; '' if it has none.
        associates  list of tuples (associated ipppssoot, memtype) of the association.

    Returns:    the lower-case observation ID.
    """
    if asn_id and rootname in {associate for (associate, _) in associates}:
        return asn_id.lower()
    return rootname

def needs_source_detector_ids(hst_dictionary):
    """True if an association's detector IDs must come from the exposures it combines.

    These are a combined ACS/WFC or WFC3/UVIS image, whose CCDCHIP is -999, and a
    COS/FUV spectrum that names no segment: one combining exposures that recorded
    nothing (EXPFLAG = NO DATA), whose table has no rows and whose header may lack
    SEGMENT (e.g., 16211's ledm06010).

    Input:
        hst_dictionary  the HST dictionary of the association's combined product.

    Returns:    True if use_source_detector_ids should replace its detector IDs.
    """
    channel = (hst_dictionary['instrument_id'], hst_dictionary['channel_id'])
    if channel in CCDCHIP_CHANNELS:
        return True
    return (channel == ('COS', 'FUV')
            and not set(hst_dictionary.get('detector_ids', [])) - {'UNK'})

def use_source_detector_ids(hst_dictionary, fullpaths, spt_hdulist):
    """Replace the detector IDs of a combined product with those of the exposures it
    combines.

    A combined ACS/WFC or WFC3/UVIS image's HDUs have CCDCHIP = -999, which
    fill_hst_dictionary takes to mean both chips, and which maps each such HDU to no
    detector. Those HDUs are removed from "detector_id_vs_extver", so that they take the
    exposures' detector IDs. A COS/FUV spectrum's targeted detectors are its detectors,
    so they are replaced too.

    Inputs:
        hst_dictionary  the HST dictionary of the combined product, updated in place.
        fullpaths       paths to the exposures' reference files, e.g., raw files.
        spt_hdulist     HDU list of the association's SPT file.
    """
    detector_ids = set()
    for fullpath in fullpaths:
        with pyfits.open(fullpath) as hdulist:
            source_dictionary = fill_hst_dictionary(hdulist, spt_hdulist, fullpath,
                                                    pdslogger.NullLogger())
        detector_ids |= set(source_dictionary['detector_ids'])

    detector_ids = sorted(detector_ids - {'UNK'})
    if detector_ids:
        hst_dictionary['detector_ids'] = detector_ids
        if 'detector_id_vs_extver' in hst_dictionary:
            hst_dictionary['detector_id_vs_extver'] = {
                extver: detector_id for (extver, detector_id)
                in hst_dictionary['detector_id_vs_extver'].items() if detector_id}
        if hst_dictionary['instrument_id'] == 'COS':
            hst_dictionary['targeted_detector_ids'] = detector_ids

def association_product_dicts(ipppssoot_dict):
    """Return the basename dicts of an association's own combined products, whose
    headers give the association's metadata. The exceptions are the chips of ACS/WFC and
    WFC3/UVIS images, which come from the exposures (see CCDCHIP_CHANNELS).

    These are the IPPPSSOOT's own files having the highest-precedence suffixes of
    suffix_info.REF_SUFFIXES, e.g., the drz and drc of an ACS association.

    Input:
        ipppssoot_dict  the dictionary of one IPPPSSOOT within the labeler, containing
                        "associates", "all_suffixes", and a basename dict per suffix.

    Returns:    a list of basename dicts, sorted by suffix; empty if the IPPPSSOOT has
                no associates or none of these suffixes.
    """
    if not ipppssoot_dict['associates']:
        return []
    for suffixes in suffix_info.REF_SUFFIXES:
        own_suffixes = sorted(suffixes & ipppssoot_dict['all_suffixes'])
        if own_suffixes:
            return [ipppssoot_dict[suffix] for suffix in own_suffixes]
    return []

##########################################################################################

def get_browse_lids(basename_dict, logger=None):
    """Return the LIDs of the browse products for one FITS file.

    A browse product is a JPEG or PNG preview, downloaded from MAST or generated by
    picmaker, that shares the IPPPSSOOT of the FITS file it depicts. It is found either in the same directory as the
    FITS file (the layout of a MAST download) or in the sibling browse collection, at
    <program>/<browse collection>/visit_<ss>/ when the FITS file is at
    <program>/<data collection>/visit_<ss>/ (the layout of staging and of a bundle). Only
    previews that are present are returned, so a label never refers to a browse product
    that does not exist.

    Input:
        basename_dict   the info for one FITS file; must contain "fullpath", "ipppssoot",
                        "suffix", "instrument_id", and "hst_dictionary".
        logger          pdslogger to use; None to skip logging.

    Returns:    a sorted list of unique browse product LIDs, e.g.,
                ["urn:nasa:pds:hst_07885:browse_nicmos_raw:n4wl01xdq"].
    """

    directory = os.path.dirname(basename_dict['fullpath'])
    visit_dirname = os.path.basename(directory)
    program_dir = os.path.dirname(os.path.dirname(directory))
    ipppssoot = basename_dict['ipppssoot']
    instrument_id = basename_dict['instrument_id']
    proposal_id = str(basename_dict['hst_dictionary']['hst_proposal_id']).zfill(5)

    lids = set()
    for browse_suffix in suffix_info.data_to_browse_suffixes(basename_dict['suffix'],
                                                             instrument_id):
        collection = suffix_info.browse_collection_name(browse_suffix, instrument_id)
        sibling_dir = os.path.join(program_dir, collection, visit_dirname)
        for ext in suffix_info.BROWSE_EXTENSIONS:
            browse_name = f'{ipppssoot}_{browse_suffix}.{ext}'
            browse_path = os.path.join(directory, browse_name)
            if not os.path.isfile(browse_path):
                browse_path = os.path.join(sibling_dir, browse_name)
            if not os.path.isfile(browse_path):
                continue
            browse_id = suffix_info.product_id(ipppssoot, browse_suffix)
            lids.add(f'urn:nasa:pds:hst_{proposal_id}:{collection}:{browse_id}')
            if logger:
                logger.debug('Browse product found', browse_path)

    return sorted(lids)

def get_filepaths(directories, root='', match_pattern='', extension='.fits'):
    """Generate a list of file paths for processing.

    Input:
        directories     directory path or a list of directory paths.
        root            optional path to prepend to each directory path.
        match_pattern   optional fnmatch pattern to use to filter the returned list.
    """

    # Allow directories to be a single string
    if isinstance(directories, str):
        directories = [directories]

    # Prepare to strip off the root
    if root:
        root = root.rstrip('/') + '/'
        lroot = len(root)
    else:
        lroot = 0

    # Find file paths
    filepaths = []
    for directory in directories:
        fulldir = os.path.join(root, directory)
        for local_root, dirs, files in os.walk(fulldir):

            # Apply the match pattern if provided
            if match_pattern:
                files = [f for f in files if fnmatch.fnmatch(f, match_pattern)]

            # FITS files only
            files = [file for file in files if file.endswith(extension)]

            # Apply the necessary portion of the local root
            filepaths += [os.path.join(local_root[lroot:], file) for file in files]

    filepaths.sort()
    return filepaths

##########################################################################################

# Order of columns in an association table
MEMNAME = 0
MEMTYPE = 1

def read_associations(hdulist, basename):
    """Read the specified ASN file and return the list of associated IPPPSSOOT values in
    a dictionary keyed by each combined IPPPSSnnn. Each item in the list is a tuple
    (IPPPSSOOT value, memtype), where memtype has been truncated if it contains a suffix
    (following the dash).

    With several products, each "PROD-<key>" gets the exposures "EXP-<key>", except that
    the dither-combined product "PROD-DTH" gets every exposure of the association; e.g.,
    in a dithered CR-SPLIT association, "PROD-CR1" and "PROD-CR2" each get their own
    exposures and "PROD-DTH" gets all of them.
    """

    table = hdulist[1].data

    # Identify all the products and their keys
    products = [rec for rec in table if rec[MEMTYPE].startswith('PROD')]
    if not products:
        raise IOError(f'No product MEMTYPES found in {basename}')

    if len(products) == 1:
        product = products[0][MEMNAME].lower()
        exposures = [(rec[MEMNAME].lower(), rec[MEMTYPE]) for rec in table
                     if not rec[MEMTYPE].startswith('PROD')]
        associations = {product: exposures}

    else:
        # products should be "PROD-<key>"
        product_by_key = {rec[MEMTYPE].partition('-')[2]:rec[MEMNAME].lower()
                          for rec in products}
        if '' in product_by_key:
            raise IOError(f'Inconsistent product MEMTYPES in {basename}; ' +
                          'should all be "PROD-<key>"')

        associations_by_key = {key:list() for key in product_by_key}
        for rec in table:
            (memtype, _, key) = rec[MEMTYPE].partition('-')
            if memtype == 'PROD':
                continue

            if key not in associations_by_key:
                raise IOError(f'MEMTYPE does not match product keys in {basename}: ' +
                              rec[MEMTYPE])

            associations_by_key[key].append((rec[MEMNAME].lower(), memtype))

        # The dither-combined product combines every exposure
        if 'DTH' in associations_by_key and not associations_by_key['DTH']:
            associations_by_key['DTH'] = [pair for (key, pairs)
                                          in associations_by_key.items()
                                          for pair in pairs]

        associations = {}
        for key, product in product_by_key.items():
            associations[product] = associations_by_key[key]

    return associations

##########################################################################################

def fill_modification_date(basename_dict, info_by_ipppssoot, logger):
    """Fill in the modification date associated with this basename."""

    # Return if this modification date is already filled in
    if basename_dict.get('modification_date', ''):
        return

    # Determine the earliest date for this IPPPSSOOT from the TRL if any
    ipppssoot_dict = info_by_ipppssoot[basename_dict['ref_ipppssoot']]
    trl_dates = list(ipppssoot_dict['timetags'].values())
    earliest_trl_date = min(trl_dates) if trl_dates else '0000'     # year zero

    # If this file has no internal date, make sure its date is no earlier than the
    # earliest TRL date
    internal_date = basename_dict['internal_date']
    if not internal_date:
        internal_date = earliest_trl_date

    # Derived products should not be older than the earliest TRL date
    if basename_dict['processing_level'] not in ('Ancillary', 'Raw'):
        internal_date = max(internal_date, earliest_trl_date)

    # This avoids a possible infinite loop, even if blank
    basename_dict['modification_date'] = internal_date

    # Check for the modification dates of priors, recursively
    dates_found = [internal_date]
    for (prior_ipppssoot, prior_suffix) in basename_dict['prior_pairs']:
        prior_basename_dict = info_by_ipppssoot[prior_ipppssoot][prior_suffix]
        fill_modification_date(prior_basename_dict, info_by_ipppssoot, logger)
        dates_found.append(prior_basename_dict['modification_date'])

    # Select the latest date
    latest_date = max(dates_found)

    # Fill in hh:mm:ss from TRL timetag dictionary if necessary and possible
    if latest_date in ipppssoot_dict['timetags']:
        latest_date = ipppssoot_dict['timetags'][latest_date]
    elif 'T' not in latest_date:
        logger.debug(f'No hh:mm:ss for {latest_date}', basename_dict['fullpath'])

    basename_dict['modification_date'] = latest_date
    if latest_date == '0000':
        logger.warn('Modification date unknown', basename_dict['fullpath'])
    else:
        logger.info('Modification date = ' + latest_date, basename_dict['fullpath'])

##########################################################################################
