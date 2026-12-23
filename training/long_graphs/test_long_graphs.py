import json
import xml.etree.ElementTree as ET
from collections import Counter

import cv2
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor

from cyclopeptide2d import LayoutResult, render_annotated_png, render_drawing, render_png
from training.long_graphs.audit import audit
from training.long_graphs.compare import compare, passes
from training.long_graphs.drawing import drawing_report
from training.long_graphs.render import draw


@pytest.fixture
def alanine_layout():
    molecule = Chem.MolFromSmiles('N[C@@H](C)C(=O)O')
    rdDepictor.Compute2DCoords(molecule)
    conformer = molecule.GetConformer()
    for i, point in enumerate(conformer.GetPositions()):
        conformer.SetAtomPosition(i, point * 20)
    return LayoutResult(molecule, {'qa_pass': True})


def test_rendered_coordinates_and_bond_directions(alanine_layout):
    layout = alanine_layout
    molecule = layout.molecule
    image, points, prepared = render_annotated_png(layout, width=384, height=256)
    assert image == render_png(layout, width=384, height=256)
    raster = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert raster.shape == (256, 384)
    assert points.shape == (molecule.GetNumAtoms(), 2)
    for x, y in points.round().astype(int):
        assert raster[y - 10:y + 11, x - 10:x + 11].min() < 128
    assert any(b.GetBondDir() in (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH)
               for b in prepared.GetBonds())
    assert all(b.GetBondDir() == Chem.BondDir.NONE for b in molecule.GetBonds())


def test_visible_structure_requires_labels_bonds_and_resolved_stereo(alanine_layout):
    molecule = alanine_layout.molecule
    svg, positions = render_drawing(alanine_layout, width=600, height=500)
    report = drawing_report(svg, molecule, positions)
    assert report['accepted'] and report['visible_stereo_roundtrip']
    assert not drawing_report(svg, molecule, positions, scale=.02)['accepted']
    root = ET.fromstring(svg)
    for item in list(root):
        classes = item.get('class', '').split()
        if 'bond-0' in classes or classes == ['atom-0']:
            root.remove(item)
    report = drawing_report(ET.tostring(root, encoding='unicode'), molecule, positions)
    assert not report['accepted']
    assert not report['visible_atom_label_coverage']
    assert not report['visible_bond_coverage']


def test_linear_peptide_preserves_atom_order_and_stereo(tmp_path):
    from peptidecore import from_helm

    from training.long_graphs.corpus import group_partition
    from training.long_graphs.markush import aligned
    from training.long_graphs.topologies import draw_record

    helm = 'PEPTIDE1{Q.P}$$$$V2.0'
    smiles = from_helm(helm).smiles
    record = dict(id='38c5e21a', stratum='linear_short', helm=helm,
                  composition_group='qp', chemical_record={'smiles': smiles})
    assert draw_record(record, tmp_path, max_tokens=8) == 'length'
    assert not list(tmp_path.glob('*.png'))
    row = draw_record(record, tmp_path)
    assert row['split'] == group_partition('qp')
    assert row['SMILES'] == smiles
    mol = Chem.MolFromSmiles(smiles)
    assert not any(len(ring) > 5 for ring in mol.GetRingInfo().AtomRings())
    assert aligned(row, mol)
    assert sum(edge[2] in (5, 6) for edge in json.loads(row['edges'])) == 2
    record['chemical_record']['smiles'] = 'CC'
    with pytest.raises(ValueError, match=record['id']):
        draw_record(record, tmp_path)


def test_topology_selection_excludes_compositions_and_stereo_siblings():
    from training.long_graphs.topologies import select

    def record(group, smiles):
        return dict(composition_group=group, chemical_record={'smiles': smiles})

    first = record('a', 'C[C@H](O)N')
    rows = [first, record('b', 'C[C@@H](O)N'), record('held', 'CCO'), record('d', 'CC')]
    assert list(select(rows, {'CC'}, {'held'})) == [first]


def test_unverified_pose_is_rejected(tmp_path):
    path = tmp_path / 'in.mol'
    Chem.MolToMolFile(Chem.MolFromSmiles('CCO'), str(path))
    assert draw(path, tmp_path) == 'layout'
    assert not list(tmp_path.glob('*.png'))


def test_paired_regression():
    old = [dict(kind='small', file_path='a', SMILES='CC', target='CC', prediction='CC')]
    new = [dict(old[0], prediction='C')]
    stats = compare(old, new)
    assert stats['small']['lost'] == 1
    with pytest.raises(ValueError):
        compare(old, [])
    with pytest.raises(ValueError):
        compare(old, [dict(new[0], file_path='b')])
    with pytest.raises(ValueError):
        compare(old * 2, new * 2)
    with pytest.raises(ValueError):
        compare(old, [dict(new[0], sha256='changed')])


def test_release_requires_long_gain_and_both_controls():
    metrics = {name: Counter(total=10, scored=10, baseline=1, candidate=1)
               for name in ('macrocycle', 'package', 'small', 'markush')}
    assert not passes(metrics)
    metrics['package'].update(candidate=1, gained=1)
    assert not passes(metrics)
    metrics['package'].update(candidate=5, gained=5)
    assert passes(metrics)
    extra = dict(small=Counter(total=10, scored=10, baseline=2, candidate=1))
    metrics['small']['candidate'] = 3
    assert not passes(metrics, extra)
    assert not passes(metrics, dict(rgroup_large=extra['small']))
    metrics['markush']['scored'] = 9
    assert not passes(metrics)
    metrics['markush']['scored'] = 10
    del metrics['small']
    assert not passes(metrics)


def test_release_checks_each_topology_and_ignores_unlabelled_probes():
    controls = {name: Counter(total=10, scored=10, baseline=2, candidate=2)
                for name in ('small', 'markush')}
    controls['package'] = Counter(total=10, scored=10, baseline=0, candidate=10, gained=10)
    probes = dict(patent=Counter(total=9))
    assert passes(controls, probes)
    gain = Counter(total=10, scored=10, baseline=2, candidate=7, gained=5)
    loss = Counter(total=10, scored=10, baseline=3, candidate=2, lost=1)
    assert not passes(controls, probes, dict(branched=loss, linear_short=gain))
    assert not passes(controls, dict(branched=gain), dict(branched=loss))
    assert not passes(controls, dict(patent=loss))
    assert not passes(controls, dict(patent=Counter(total=9, invalid_reference=1)))


def test_unlabelled_probe_does_not_count_as_exact():
    row = dict(kind='probe', file_path='a', SMILES='', target=None, prediction=None)
    assert compare([row], [row])['probe']['scored'] == 0


def test_split_audit_rejects_stereo_siblings(tmp_path):
    manifests = {}
    for name, mark in [('train', '@'), ('test', '@@')]:
        image = tmp_path / name
        image.write_text(name)
        manifest = tmp_path / f'{name}.csv'
        manifest.write_text(f'file_path,SMILES\n{image},N[C{mark}H](C)C(=O)O\n')
        manifests[name] = [manifest]
    with pytest.raises(ValueError, match='Structure shared'):
        audit(manifests)
    (tmp_path / 'test').write_text('train')
    with pytest.raises(ValueError, match='Duplicate image'):
        audit(manifests)


def test_split_audit_rejects_shared_compositions(tmp_path):
    manifests = {}
    for name, smiles in [('train', 'CCO'), ('test', 'COC')]:
        image = tmp_path / name
        image.write_text(name)
        manifest = tmp_path / f'{name}.csv'
        manifest.write_text(f'file_path,SMILES,composition_group\n{image},{smiles},group\n')
        manifests[name] = [manifest]
    with pytest.raises(ValueError, match='Composition shared'):
        audit(manifests)


def test_markush_indices_are_significant():
    old = dict(kind='markush', file_path='a', SMILES='[1*]C', target='[1*]C', prediction='[1*]C')
    new = dict(old, prediction='[2*]C')
    assert compare([old], [new])['markush']['lost'] == 1


def test_rejected_layout_has_no_training_render():
    with pytest.raises(ValueError, match='geometry_qa'):
        render_annotated_png(LayoutResult(None, {'qa_pass': False}), width=384, height=384)


def test_invalid_reference_is_reported():
    row = dict(kind='markush', file_path='a', SMILES='[Ar]*C1CO1', target=None, prediction=None)
    group = compare([row], [row])['markush']
    assert group['invalid_reference'] == 1
    assert group['scored'] == 0


def test_partition_groups_stereoisomers():
    from training.long_graphs.corpus import partition

    assert partition('N[C@H](C)C(=O)O') == partition('N[C@@H](C)C(=O)O')


def test_corpus_excludes_seen_and_duplicate_structures(tmp_path):
    from training.long_graphs.corpus import select

    source = tmp_path / 'source.csv'
    held = tmp_path / 'held.csv'
    a, b = 'C' * 140, 'C' * 150
    source.write_text(f'SMILES\n{a}\n{b}\n{b}\nCC\n')
    held.write_text(f'SMILES\n{a}\n')
    stats = Counter()
    assert list(select(source, [held], 10, stats)) == [b]
    assert stats == Counter(duplicate=2, selected=1, size=1)


def test_real_panel_excludes_ambiguous_images_before_scoring(tmp_path):
    from training.long_graphs.real_panel import select

    path = tmp_path / 'a.png'
    other = tmp_path / 'b.png'
    path.write_bytes(b'a')
    other.write_bytes(b'b')
    smiles = 'NCC(=O)' * 21 + 'O'
    row = dict(SMILES=smiles, file_path=str(path))
    assert len(select([row, dict(row, file_path=str(other))])) == 1
    assert not select([row, dict(row, SMILES='CC')])
    assert not select([dict(row, SMILES='CC'), row])
    group = select([dict(row, SMILES='NCC(=O)' * 32 + '*')])
    assert group[0]['kind'] == 'rgroup_large'


def test_layout_audit_counts_only_interior_crossings():
    from training.long_graphs.layout_audit import geometry, longest_line

    row = dict(SMILES='CCCC', file_path='test', edges='[[0,1,1],[1,2,1],[2,3,1]]',
               node_coords='[[0,0],[1,1],[0,1],[1,0]]')
    assert geometry(row)['crossings'] == 1
    row['node_coords'] = '[[0,0],[1,0],[1,1],[0,1]]'
    assert geometry(row)['crossings'] == 0
    image = np.full((128, 128), 255, np.uint8)
    with pytest.raises(ValueError):
        longest_line(image)
    cv2.line(image, (10, 10), (100, 100), 0, 2)
    assert longest_line(image) > 1024
