from molsight.structure import structure_equal


def test_position_variation_follows_reordered_components():
    source = "C*.c1ncc(O)cc1 |m:1:2.3|"
    assert structure_equal(source, "c1ncc(O)cc1.C* |m:8:1.0|")
    assert not structure_equal(source, "c1ncc(O)cc1.C* |m:8:1.2|")


def test_position_variation_preserves_imine_stereochemistry():
    source = (
        r"*C.*C.OC1=CC=CC=C1/C=N/CC/N=C\C1=C(O)C=CC=C1"
        " |$R1;;R2;;;;;;;;;;;;;;;;;;;;;$,m:1:7.8.6.9.10.5,m:3:20.18.21.22.23.17|"
    )
    stereo_omitted = source.replace("/C=N/", "/C=N", 1)
    assert not structure_equal(source, stereo_omitted)
