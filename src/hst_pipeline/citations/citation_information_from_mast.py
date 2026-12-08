##########################################################################################
# citations/citation_information_from_mast.py
#
# Extract citation information from a MAST proposal search page, the fallback for early
# programs that have no Phase 2 file (.apt or .pro) at STScI, or, for those whose page is
# empty, from a summary of MAST's observation records.
##########################################################################################

import html
import json
import re
from collections import Counter

from .cycles import cycles_in_title

# The page for a proposal, e.g., https://archive.stsci.edu/proposal_search.php?id=1086&...
# contains (on separate lines, among others):
#   <h2 align='center'>DO NEPTUNE AND PLUTO HAVE RINGS?<br> HST Proposal 1086</h2>
#   <center><H3>Robert Bless <span ...>(...)</span><br>University of ...</H3></center>
#   <b>Cycle: </b>1<br>
#   <B>Proposal type:</B>   GTO/HSP<br>
#   <HR><H2>Proposal Abstract</H2>
#   <p> The origin of planetary ring systems ... </p><hr/>

TITLE_REGEX = re.compile(r"<h2 align='center'>(.*?)<br>\s*HST Proposal (\d+)\s*</h2>",
                         re.I | re.S)
PI_REGEX = re.compile(r'<center>\s*<h3>(.*?)<span', re.I | re.S)
CYCLE_REGEX = re.compile(r'<b>Cycle:\s*</b>\s*(\d+)', re.I)
TYPE_REGEX = re.compile(r'<b>Proposal type:</b>\s*([^<]*?)\s*<br>', re.I)
ABSTRACT_REGEX = re.compile(r'<h2>Proposal Abstract</h2>\s*<p>(.*?)</p>', re.I | re.S)

# Early abstracts end with the proposal's revision history, which is not part of it
REVISION_HISTORY_REGEX = re.compile(r'\s*Revision History:.*', re.S)

def _text(fragment):
    """Return the plain text of an HTML fragment, with tags removed, entities decoded,
    and whitespace collapsed.

    Input:
        fragment    a string of HTML.

    Returns:    the plain text.
    """
    text = html.unescape(re.sub(r'<[^>]*>', ' ', fragment))
    return ' '.join(text.split())

def citation_information_from_mast(filename):
    """Return tuple (propno, category, cycle, authors, title, submission_year,
    timing_year, abstract) from a saved MAST proposal search page.

    The page names only the PI, so the PI is the only author. It gives no submission or
    timing year, so both are returned as zero and the publication year falls back to
    the end of the cycle.

    Input:
        filename    path to the saved HTML page.

    Returns:    the tuple of citation information.

    Raises:     ValueError if the page lacks the proposal number, PI, title, or cycle,
                e.g., because MAST has no proposal with that ID.
    """
    with open(filename, encoding='utf-8', errors='replace') as f:
        page = f.read()

    match = TITLE_REGEX.search(page)
    if not match:
        raise ValueError('missing title and proposal number in ' + filename)
    title = _text(match.group(1))
    propno = int(match.group(2))

    match = PI_REGEX.search(page)
    pi = _text(match.group(1)) if match else ''
    if not pi:
        raise ValueError('missing PI in ' + filename)

    match = CYCLE_REGEX.search(page)
    if not match:
        raise ValueError('missing cycle number in ' + filename)
    cycle = int(match.group(1))

    match = TYPE_REGEX.search(page)
    category = _text(match.group(1)) if match else ''

    match = ABSTRACT_REGEX.search(page)
    abstract = _text(match.group(1)) if match else ''
    abstract = REVISION_HISTORY_REGEX.sub('', abstract)

    return (propno, category, cycle, [pi], title, 0, 0, abstract)

##########################################################################################
# From MAST's observation records
##########################################################################################

# Some observation titles end with the program's scheduling priority, e.g., "Search for
# Evidence of Active Ice Volcanism on Europa Cycle3 - High"; it is not part of the title.
PRIORITY_SUFFIX_REGEX = re.compile(r'[\s/-]*\b(?:HIGH|MEDIUM|LOW)\s*$', re.I)

# Cycle 1 began on 1 July 1991 (MJD 48438); a program observed only before then belongs
# to Cycle 0, the verification period after launch.
CYCLE_1_START_MJD = 48438.0

# The cycles of programs whose cycle neither their title nor their observation dates
# give, keyed by proposal number. 2957 is a Director's Discretionary program observed in
# October 1991, during Cycle 1; the program numbers around it belong to Cycles 0, 1, and
# 2, so they don't settle it.
CYCLE_OVERRIDES = {
    2957: 1,
}

def summarize_observations(table):
    """Return the citation info that MAST's observation records give for a program, as a
    dictionary with keys "proposal_id", "proposal_type", "proposal_pi", "obs_title", and
    "last_observation_mjd". Each string is the one most observations give.

    Input:
        table    MAST's observation table for the program, unfiltered.

    Returns:    the dictionary.

    Raises:     ValueError if the table is empty.
    """
    if len(table) == 0:
        raise ValueError('MAST has no observation records')

    def most_common(column):
        values = [str(value).strip() for value in table[column]
                  if str(value).strip() not in ('', '--')]
        return Counter(values).most_common(1)[0][0] if values else ''

    return {
        'proposal_id': int(most_common('proposal_id') or 0),
        'proposal_type': most_common('proposal_type'),
        'proposal_pi': most_common('proposal_pi'),
        'obs_title': most_common('obs_title'),
        'last_observation_mjd': max(float(value) for value in table['t_max']),
    }

def write_observation_summary(summary, filename):
    """Write a summary from summarize_observations() as JSON.

    Input:
        summary     the dictionary.
        filename    the path of the file to write.
    """
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
        f.write('\n')

def cycle_of_observations(title, last_observation_mjd):
    """Return the cycle of a program known only from MAST's observation records: the
    cycle its title names, or Cycle 0 if it was observed only before Cycle 1 began. A
    title that names more than one cycle, as in "... Cycle 3 - High, Carryover to Cycle
    4", is ignored (see cycles_in_title()).

    Input:
        title                   the program's title.
        last_observation_mjd    the MJD of the end of its last observation.

    Returns:    the cycle number.

    Raises:     ValueError if neither gives the cycle.
    """
    cycles = cycles_in_title(title)
    if cycles:
        return cycles[0]
    if last_observation_mjd < CYCLE_1_START_MJD:
        return 0
    raise ValueError('cannot tell the cycle from the title or the observation dates')

def citation_information_from_observations(filename):
    """Return tuple (propno, category, cycle, authors, title, submission_year,
    timing_year, abstract) from a summary of MAST's observation records written by
    write_observation_summary().

    The records name only the PI, so the PI is the only author, and they have no
    abstract. They give no submission or timing year, so both are returned as zero and the
    publication year falls back to the end of the cycle.

    Input:
        filename    path to the JSON summary.

    Returns:    the tuple of citation information.

    The cycle is the one CYCLE_OVERRIDES gives for the program, if any; otherwise see
    cycle_of_observations().

    Raises:     ValueError if the summary lacks the proposal number, PI, or title, or the
                cycle cannot be told.
    """
    with open(filename, encoding='utf-8') as f:
        summary = json.load(f)

    propno = int(summary.get('proposal_id') or 0)
    if not propno:
        raise ValueError('missing proposal number in ' + filename)
    pi = summary.get('proposal_pi', '').strip()
    if not pi:
        raise ValueError('missing PI in ' + filename)
    title = PRIORITY_SUFFIX_REGEX.sub('', summary.get('obs_title', '')).strip()
    if not title:
        raise ValueError('missing title in ' + filename)

    if propno in CYCLE_OVERRIDES:
        cycle = CYCLE_OVERRIDES[propno]
    else:
        try:
            cycle = cycle_of_observations(title, summary['last_observation_mjd'])
        except ValueError as e:
            raise ValueError(f'{e} in {filename}') from None

    return (propno, summary.get('proposal_type', ''), cycle, [pi], title, 0, 0, '')
