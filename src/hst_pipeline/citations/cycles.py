##########################################################################################
# citations/cycles.py
#
# Recognizing the HST cycle that a proposal title names.
##########################################################################################

import re

# A cycle named in a proposal title, e.g., "Cycle 4", "Cycles 4", "Cyc 3", "CYCLE1",
# "CYC2HIGH", or "Cycle One"; group 1 is the number or number word.
CYCLE_IN_TITLE = re.compile(r'\bcyc(?:les?)?[\s_-]*(\d+|(?:one|two|three|four|five|'
                            r'six|seven|eight|nine|ten)\b)', re.IGNORECASE)
CYCLE_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
               'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}

def cycles_in_title(title):
    """Return the list of cycle numbers that a proposal title names, in order.

    Input:
        title    a proposal title.

    Returns:    a list of ints, e.g., [3] for "Search for ... on Europa Cycle3 - High".
    """
    cycles = []
    for match in CYCLE_IN_TITLE.finditer(title):
        number = match.group(1).lower()
        cycles.append(int(number) if number.isdigit() else CYCLE_WORDS[number])
    return cycles
