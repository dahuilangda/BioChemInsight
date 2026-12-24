import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from cyclopeptide2d import depict_record, depict_source_pose, render_drawing
from cyclopeptide2d.geometry import crossing_bonds
from peptidecore import from_helm
from training.long_graphs.crossings import crossing_layouts, draw_pair, validate_pairs
from training.long_graphs.markush import aligned
from training.long_graphs.render import render_layout
from training.long_graphs.train import digest


@pytest.fixture
def source(tmp_path):
    helm = 'PEPTIDE1{D.D.K.[meF].T.W.N.P.G.R.L.Y}$PEPTIDE1,PEPTIDE1,12:R2-1:R1$$$V2.0'
    layout = depict_record(from_helm(helm), seed=42)
    return dict(render_layout(layout, tmp_path), split='dev')


def test_crossing_requires_explicit_single_bond(source):
    molecule = Chem.MolFromSmiles(source['SMILES'])
    points = np.asarray(json.loads(source['node_coords'])) * 1024
    layout, _, _ = next(crossing_layouts(molecule, points, np.random.default_rng(7)))
    assert layout.report['metrics']['bond_crossings'] == 1
    assert not depict_source_pose(layout.molecule).accepted
    assert not depict_source_pose(layout.molecule, overpass=-1).accepted
    a, b, fraction = layout.report['overpass']
    index = layout.molecule.GetBondBetweenAtoms(a, b).GetIdx()
    assert depict_source_pose(layout.molecule, overpass=index).accepted
    svg, _ = render_drawing(layout)
    assert .1 <= fraction <= .9
    assert 'stroke:#FFFFFF' in svg


def test_paired_crossing_preserves_graph_and_bond_lengths(source, tmp_path):
    plain, crossed = draw_pair(source, tmp_path)
    molecule = Chem.MolFromSmiles(source['SMILES'])
    validate_pairs([plain, crossed])
    with pytest.raises(ValueError, match='pair'):
        validate_pairs([plain, dict(crossed, a=-1)])
    with pytest.raises(ValueError, match='Unexpected'):
        validate_pairs([plain, dict(plain, crossed=1)])
    assert plain['sha256'] != crossed['sha256']
    assert (plain['a'], plain['b']) == (crossed['a'], crossed['b'])
    distances = []
    for index, row in enumerate((plain, crossed)):
        assert row['source'] == source['sha256']
        assert row['SMILES'] == source['SMILES']
        assert row['sha256'] == digest(Path(row['file_path']))
        assert row['crossed'] == index
        assert aligned(row, molecule)
        xy = np.array(json.loads(row['node_coords']))
        edges = np.array(json.loads(row['edges']))[:, :2]
        left, right = crossing_bonds(edges, xy)
        assert len(left) == index
        if index:
            assert any(set(edges[i]) == {row['a'], row['b']} for i in (left[0], right[0]))
        lengths = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
        distances.append(np.sort(lengths) / np.median(lengths))
    np.testing.assert_allclose(*distances, atol=1e-6)
    with pytest.raises(ValueError):
        draw_pair(dict(source, sha256='invalid'), tmp_path)
