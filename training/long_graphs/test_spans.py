import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from cyclopeptide2d import depict_record
from peptidecore import from_helm
from training.long_graphs.markush import aligned
from training.long_graphs.render import render_layout
from training.long_graphs.spans import bridges, draw_set
from training.long_graphs.train import digest


def test_stretch_only_moves_a_branch_without_changing_identity(tmp_path):
    helm = 'PEPTIDE1{D.D.K.[meF].T}$PEPTIDE1,PEPTIDE1,5:R2-1:R1$$$V2.0'
    layout = depict_record(from_helm(helm), seed=42)
    source = render_layout(layout, tmp_path)
    source.update(split='dev', composition_group='test')
    output = tmp_path / 'series'
    output.mkdir()
    variants = draw_set(source, output, [1., 3., 6.75])
    assert [r['factor'] for r in variants] == [1., 3., 6.75]
    assert len({(r['a'], r['b']) for r in variants}) == 1
    molecule = Chem.MolFromSmiles(source['SMILES'])
    assert len(list(output.iterdir())) == len(variants)
    for row in variants:
        assert row['split'] == 'dev' and row['composition_group'] == 'test'
        assert row['source'] == source['sha256'] and row['SMILES'] == source['SMILES']
        assert digest(Path(row['file_path'])) == row['sha256']
        assert aligned(row, molecule)
        xy = np.array(json.loads(row['node_coords']))
        bonds = np.array(json.loads(row['edges']))
        lengths = np.linalg.norm(xy[bonds[:, 0]] - xy[bonds[:, 1]], axis=1)
        ratio = np.linalg.norm(xy[row['a']] - xy[row['b']]) / np.median(lengths)
        assert ratio == pytest.approx(row['factor'])
        if row['factor'] == 1:
            original = lengths / np.median(lengths)
        else:
            relative = lengths / np.median(lengths)
            assert np.count_nonzero(~np.isclose(relative, original)) == 1
    with pytest.raises(ValueError):
        draw_set(dict(source, sha256='invalid'), output, [1., 3.])


def test_stretch_rejects_rings_and_terminal_bonds():
    assert not list(bridges(Chem.MolFromSmiles('CCC1CCCCC1')))
    options = list(bridges(Chem.MolFromSmiles('CCCNCC')))
    assert options == [(3, 2, (0, 1, 2))]
