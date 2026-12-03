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

# Another cycle listed right after one, as in "Cycles 25 & 26", "Cycle 11 and 12", or
# "Cycles 6-11". The second number has at most two digits, so that a year, as in
# "Cycle 2 - 1993", is not taken for a cycle.
MORE_CYCLES = re.compile(r'\s*(?:&|and|,|-|/|to|through|thru)\s*(?:\d{1,2}|one|two|'
                         r'three|four|five|six|seven|eight|nine|ten)\b', re.IGNORECASE)

def cycles_in_title(title):
    """Return the list of cycle numbers that a proposal title names, or an empty list if
    it names more than one cycle, e.g., "Supernovae: Cycles 25 & 26" or "Europa Cycle 3 -
    High, Carryover to Cycle 4". Such a title doesn't say which cycle the program
    belongs to, so its citation always names the cycle.

    Input:
        title    a proposal title.

    Returns:    a list of ints, e.g., [3] for "Search for ... on Europa Cycle3 - High";
                [] if the title names no cycle or more than one.
    """
    cycles = []
    for match in CYCLE_IN_TITLE.finditer(title):
        if MORE_CYCLES.match(title, match.end()):
            return []
        number = match.group(1).lower()
        cycle = int(number) if number.isdigit() else CYCLE_WORDS[number]
        if cycle not in cycles:
            cycles.append(cycle)
    return cycles if len(cycles) == 1 else []
