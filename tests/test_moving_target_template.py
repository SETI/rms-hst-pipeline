##########################################################################################
# tests/test_moving_target_template.py
#
# Tests for the moving-target elements of Pointing_Parameters in PRODUCT_LABEL.lblx.
##########################################################################################

import re

import pytest
from pdstemplate import PdsTemplate

from hst_pipeline.product_labels import TEMPLATE_PATH

BLOCK_START = '$IF(hst_dictionary["moving_target_flag"] == "UNK")\n'


def _render(flag, keywords, descriptions):
    """Render only the template's moving-target block for these dictionary values and
    return the elements it writes, as (name, value or "nil") pairs."""
    with open(TEMPLATE_PATH) as f:
        text = f.read()
    start = text.index(BLOCK_START)
    end = text.index('\n$END_IF\n', start) + len('\n$END_IF\n')
    template = PdsTemplate('moving_target_block', content=text[start:end], xml=False)
    hst_dictionary = {'moving_target_flag'        : flag,
                      'moving_target_keyword'     : keywords,
                      'moving_target_descriptions': descriptions}
    rendered = template.generate({'hst_dictionary': hst_dictionary},
                                 raise_exceptions=True)
    elements = []
    for match in re.finditer(r'<hst:(moving_target_\w+)( xsi:nil="true")?[^>]*>'
                             r'(.*?)</hst:\1>', rendered, re.S):
        value = 'nil' if match.group(2) else ' '.join(match.group(3).split())
        elements.append((match.group(1), value))
    return elements


def test_moving_target_without_description():
    # 03064's WF/PC shf headers have TARKEY1 but no MT_LVn_m keywords; the HST dictionary
    # requires at least one moving_target_description, so it is nil.
    assert _render(True, ['COMET LEVY 1990C'], []) == [
        ('moving_target_flag', 'true'),
        ('moving_target_keyword', 'COMET LEVY 1990C'),
        ('moving_target_description', 'nil'),
    ]


def test_moving_target_without_keyword():
    assert _render(True, [], ['STD = JUPITER']) == [
        ('moving_target_flag', 'true'),
        ('moving_target_keyword', 'nil'),
        ('moving_target_description', 'STD = JUPITER'),
    ]


@pytest.mark.parametrize('flag', [True, False, 'UNK'])
def test_moving_target_elements_always_present(flag):
    elements = _render(flag, ['JUPITER', 'IO'], ['STD = JUPITER', 'STD = IO'])
    names = [name for (name, _) in elements]
    assert names.count('moving_target_flag') == 1
    assert names.count('moving_target_keyword') >= 1
    assert names.count('moving_target_description') >= 1
    if flag is True:
        assert elements[1:] == [('moving_target_keyword', 'JUPITER'),
                                ('moving_target_keyword', 'IO'),
                                ('moving_target_description', 'STD = JUPITER'),
                                ('moving_target_description', 'STD = IO')]
