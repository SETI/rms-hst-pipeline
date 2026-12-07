##########################################################################################
# tests/test_exposure_type_template.py
#
# Tests for the exposure_type element of Exposure_Parameters in PRODUCT_LABEL.lblx.
##########################################################################################

import re

import pytest
from pdstemplate import PdsTemplate

from hst_pipeline.product_labels import TEMPLATE_PATH


def _render(exposure_type):
    """Render only the template's Exposure_Parameters block for this exposure_type and
    return the exposure_type element's (value or "nil", nilReason)."""
    with open(TEMPLATE_PATH) as f:
        text = f.read()
    start = text.index('        <hst:Exposure_Parameters>\n')
    end = text.index('</hst:Exposure_Parameters>\n', start)
    template = PdsTemplate('exposure_block', content=text[start:end], xml=False)
    hst_dictionary = {'exposure_duration': 160.772, 'exposure_type': exposure_type}
    rendered = template.generate({'hst_dictionary': hst_dictionary},
                                 raise_exceptions=True)
    match = re.search(r'<hst:exposure_type( xsi:nil="true" nilReason="(\w+)")?>'
                      r'(.*?)</hst:exposure_type>', rendered)
    return ('nil' if match.group(1) else match.group(3), match.group(2))


@pytest.mark.parametrize('exposure_type,expected', [
    ('NORMAL', ('NORMAL', None)),
    ('INTERRUPTED', ('INTERRUPTED', None)),
    # EXPFLAG absent from every header
    ('UNK', ('INDETERMINATE', None)),
    # EXPFLAG blank, as in the FGS dmf files of 04669, 05641, 06258, 06272, and 06273
    ('', ('nil', 'missing')),
    ('  ', ('nil', 'missing')),
])
def test_exposure_type(exposure_type, expected):
    assert _render(exposure_type) == expected
