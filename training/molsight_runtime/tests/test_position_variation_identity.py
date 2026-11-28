from molsight.structure import structure_equal


def test_position_variation_follows_reordered_components():
    source = "C*.c1ncc(O)cc1 |m:1:2.3|"
    assert structure_equal(source, "c1ncc(O)cc1.C* |m:8:1.0|")
    assert not structure_equal(source, "c1ncc(O)cc1.C* |m:8:1.2|")
