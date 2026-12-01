from molsight.benchmark_formats import compare


def test_bracket_r_group_scoring_preserves_label_positions():
    gold = "*CO*<sep><a>0:R[1]</a><a>3:R[2]</a>"
    assert compare(gold, "[R1]CO[R2]", prediction_format="bracket-r")["resolved_exact"]
    assert not compare(gold, "[R2]CO[R1]", prediction_format="bracket-r")["resolved_exact"]
    assert not compare(gold, "[R1]CO[R2]")["parse_success"]
    assert not compare(gold, "[R1][CH2:5]O[R2]", prediction_format="bracket-r")["parse_success"]
    assert not compare(gold, "[R1]CO[Y7]", prediction_format="bracket-r")["parse_success"]
