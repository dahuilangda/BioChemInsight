import numpy as np
import pytest

from molsight.residue_links import decode_backbone_ports


def test_port_assignment_maximizes_joint_score_and_excludes_self_links():
    scores = np.array([[1., .90, .8], [.1, 1., .1], [.1, .85, 1.]])
    assert decode_backbone_ports(scores, .5) == [(0, 2), (2, 1)]


def test_unassigned_residues_and_empty_inputs():
    assert decode_backbone_ports(np.full((3, 3), .5), .5) == []
    assert decode_backbone_ports(np.empty((0, 0)), .5) == []
    with pytest.raises(ValueError, match="square matrix"):
        decode_backbone_ports(np.empty((2, 3)), .5)
