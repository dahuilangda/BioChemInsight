from utils.markdown_text import strip_html_tags

PAGE = '<table border="1"><tr><td style="width: 10%">A (<10 nM)</td><td>B &gt; 10</td></tr></table><img src="imgs/box_1_2_3_4.png"/><div>a<br/>b</div>EC50 <LOQ; Emax > 80%'


def test_only_markup_tags_are_removed():
    assert strip_html_tags(PAGE) == '   A (<10 nM)  B &gt; 10     a b EC50 <LOQ; Emax > 80%'
    assert strip_html_tags(PAGE, '') == 'A (<10 nM)B &gt; 10abEC50 <LOQ; Emax > 80%'
    assert strip_html_tags(None) == ''
