from __future__ import annotations
import itertools
import math
import time
import threading
import numpy as np


def refine_pose(mol, *, max_iterations=48, max_shift=0.32):
    from rdkit import Chem
    from scipy.optimize import minimize
    started = time.perf_counter()
    report = {'algorithm': 'bounded_source_pose', 'accepted': False}
    if mol is None or not mol.GetNumConformers() or mol.GetNumAtoms() < 2:
        return {**report, 'status': 'missing_coordinates'}
    coordinates = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    if not np.isfinite(coordinates).all():
        return {**report, 'status': 'nonfinite_coordinates'}
    if np.any(np.abs(coordinates[:, 2]) > 1e-6):
        return {**report, 'status': 'not_a_planar_source_pose'}
    reference = coordinates[:, :2].copy()
    if not np.isfinite(reference).all():
        return {**report, 'status': 'nonfinite_coordinates'}
    edges = np.asarray([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], dtype=int).reshape(-1, 2)
    if not len(edges): return {**report, 'status': 'no_bonds'}
    lengths = np.linalg.norm(reference[edges[:, 0]] - reference[edges[:, 1]], axis=1)
    positive = lengths[lengths > 1e-6]
    if not len(positive): return {**report, 'status': 'degenerate_coordinates'}
    bond_scale = float(np.median(positive))
    if np.any(lengths < bond_scale * .05):
        return {**report, 'status': 'collapsed_bond_requires_source_review'}
    origin = reference.mean(axis=0)
    source = (reference - origin) / bond_scale
    count = len(source)
    if count > 500: return {**report, 'status': 'size_budget_exceeded'}
    try: rings = list(Chem.GetSymmSSSR(mol))
    except Exception: rings = []
    ring_sets = [set(ring) for ring in rings]
    ring_atoms = set().union(*ring_sets) if ring_sets else set()
    macro_atoms = set().union(*(ring for ring in ring_sets if len(ring) > 8)) if any(len(ring) > 8 for ring in ring_sets) else set()
    pairs, targets, weights = list(map(tuple, edges)), [1.] * len(edges), [90.] * len(edges)
    turns = []; angle_specs = []
    for atom in mol.GetAtoms():
        centre = atom.GetIdx()
        neighbours = [a.GetIdx() for a in atom.GetNeighbors()]
        for left, right in itertools.combinations(neighbours, 2):
            v, w = source[left] - source[centre], source[right] - source[centre]
            area = float(v[0] * w[1] - v[1] * w[0])
            if abs(area) > 0.08: turns.append((left, centre, right, area))
            if len(neighbours) > 3 or centre in macro_atoms: continue
            common_rings = [len(ring) for ring in ring_sets if {left, centre, right} <= ring]
            smallest = min(common_rings, default=0)
            if smallest > 8:
                continue
            if smallest:
                angle = math.pi * (smallest - 2) / smallest
            elif atom.GetHybridization() == Chem.HybridizationType.SP:
                angle = math.pi
            else:
                angle = 2 * math.pi / 3
            angle_specs.append((left, centre, right, math.cos(angle)))
    angle_indices = np.asarray([spec[:3] for spec in angle_specs], dtype=int).reshape(-1, 3)
    angle_cosines = np.asarray([spec[3] for spec in angle_specs])
    pairs = np.asarray(pairs, dtype=int); targets = np.asarray(targets); weights = np.asarray(weights)
    adjacency = np.eye(count, dtype=bool)
    adjacency[edges[:, 0], edges[:, 1]] = True; adjacency[edges[:, 1], edges[:, 0]] = True
    aa, bb = np.tril_indices(count, -1)
    nearby_pairs = ~adjacency[aa, bb] & (np.linalg.norm(source[aa] - source[bb], axis=1) < .62 + 2 * math.sqrt(2) * max_shift)
    repel = np.column_stack((aa[nearby_pairs], bb[nearby_pairs]))
    anchors = np.asarray([3.5 if i in ring_atoms else 2. for i in range(count)])
    a = np.repeat(np.arange(count), len(edges)); i = np.tile(edges[:, 0], count); j = np.tile(edges[:, 1], count)
    eligible = ~adjacency[a, i] & ~adjacency[a, j]
    a, i, j = a[eligible], i[eligible], j[eligible]
    vector = source[j] - source[i]
    projection = np.clip(np.sum((source[a] - source[i]) * vector, axis=1) / np.maximum(np.sum(vector**2, axis=1), 1e-9), 0, 1)
    distance = np.linalg.norm(source[a] - source[i] - projection[:, None] * vector, axis=1)
    nearby = distance < .24 + 2 * math.sqrt(2) * max_shift
    atom_edges = np.column_stack((a[nearby], i[nearby], j[nearby]))
    def objective(flat, gradient=True):
        xy = flat.reshape(-1, 2); grad = np.zeros_like(xy)
        displacement = xy - source
        energy = float(np.sum(anchors[:, None] * displacement ** 2))
        grad += 2 * anchors[:, None] * displacement
        delta = xy[pairs[:, 0]] - xy[pairs[:, 1]]
        distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-9)
        residual = distance - targets
        energy += float(np.sum(weights * residual ** 2))
        force = (2 * weights * residual / distance)[:, None] * delta
        np.add.at(grad, pairs[:, 0], force); np.add.at(grad, pairs[:, 1], -force)
        if len(angle_indices):
            left, centre, right = angle_indices.T
            u, v = xy[left] - xy[centre], xy[right] - xy[centre]
            un = np.maximum(np.linalg.norm(u, axis=1), 1e-9)
            vn = np.maximum(np.linalg.norm(v, axis=1), 1e-9)
            cosine = np.sum(u * v, axis=1) / (un * vn)
            error = cosine - angle_cosines
            energy += float(24 * np.dot(error, error))
            du = v / (un * vn)[:, None] - cosine[:, None] * u / (un ** 2)[:, None]
            dv = u / (un * vn)[:, None] - cosine[:, None] * v / (vn ** 2)[:, None]
            gu, gv = 48 * error[:, None] * du, 48 * error[:, None] * dv
            np.add.at(grad, left, gu); np.add.at(grad, right, gv); np.add.at(grad, centre, -gu-gv)
        if len(repel):
            delta = xy[repel[:, 0]] - xy[repel[:, 1]]
            distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-9)
            gap = np.minimum(distance - .62, 0)
            energy += float(8 * np.dot(gap, gap))
            force = (16 * gap / distance)[:, None] * delta
            np.add.at(grad, repel[:, 0], force); np.add.at(grad, repel[:, 1], -force)
        if len(atom_edges):
            a, i, j = atom_edges.T
            vector = xy[j] - xy[i]
            projection = np.clip(np.sum((xy[a] - xy[i]) * vector, axis=1) / np.maximum(np.sum(vector ** 2, axis=1), 1e-9), 0, 1)
            delta = xy[a] - xy[i] - projection[:, None] * vector
            distance = np.maximum(np.linalg.norm(delta, axis=1), 1e-9)
            gap = np.minimum(distance - .24, 0)
            energy += float(5 * np.dot(gap, gap))
            force = (10 * gap / distance)[:, None] * delta
            np.add.at(grad, a, force); np.add.at(grad, i, -(1 - projection)[:, None] * force); np.add.at(grad, j, -projection[:, None] * force)
        return energy, grad.ravel()
    aa, bb = np.tril_indices(len(edges), -1)
    disjoint = (edges[aa, 0] != edges[bb, 0]) & (edges[aa, 0] != edges[bb, 1]) & (edges[aa, 1] != edges[bb, 0]) & (edges[aa, 1] != edges[bb, 1])
    edge_pairs = np.column_stack((aa[disjoint], bb[disjoint]))
    def crossings(xy):
        if not len(edge_pairs): return 0
        first, second = edges[edge_pairs[:, 0]], edges[edge_pairs[:, 1]]
        a, b = xy[first[:, 0]], xy[first[:, 1]]
        c, d = xy[second[:, 0]], xy[second[:, 1]]
        cross = lambda v, w: v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
        return int(np.sum((cross(b-a, c-a) * cross(b-a, d-a) < -1e-9) & (cross(d-c, a-c) * cross(d-c, b-c) < -1e-9)))
    initial, initial_grad = objective(source.ravel())
    if initial < 1e-5 or len(macro_atoms) == count:
        candidate = source.copy(); report['status'] = 'macrocycle_pose_fixed' if macro_atoms else 'already_clean'
    else:
        radius = np.asarray([0. if i in macro_atoms else max_shift for i in range(count)])[:, None]
        solution = minimize(objective, source.ravel(), jac=True, method='L-BFGS-B', bounds=list(zip((source - radius).ravel(), (source + radius).ravel())), options={'maxiter': max_iterations, 'maxls': 12, 'ftol': 1e-8, 'gtol': 1e-5})
        candidate = solution.x.reshape(-1, 2)
        report.update(status='refined', iterations=int(getattr(solution, 'nit', 0)))
    if not macro_atoms:
        centred = candidate - candidate.mean(axis=0)
        u, _, vt = np.linalg.svd(centred.T @ source)
        correction = np.eye(2); correction[-1, -1] = np.linalg.det(u @ vt)
        candidate = centred @ u @ correction @ vt
    report['fixed_macrocycle_atoms'] = len(macro_atoms)
    before_crossings = crossings(source)
    full_step = candidate - source
    accepted = False
    for fraction in (1., .5, .25, .125, .0625, .03125):
        candidate = source + fraction * full_step
        displacement = np.linalg.norm(candidate - source, axis=1)
        energy = float(objective(candidate.ravel())[0])
        after_crossings = crossings(candidate)
        turns_preserved = True
        for left, centre, right, area in turns:
            v, w = candidate[left] - candidate[centre], candidate[right] - candidate[centre]
            if float(v[0] * w[1] - v[1] * w[0]) * area <= 0:
                turns_preserved = False; break
        if turns_preserved and after_crossings <= before_crossings and displacement.max() <= max_shift * math.sqrt(2) + 1e-6 and energy <= initial + 1e-7:
            accepted = True; break
    report.update(rms_shift_bonds=float(np.sqrt(np.mean(displacement ** 2))), max_shift_bonds=float(displacement.max()), objective_before=float(initial), objective_after=energy, crossings_before=before_crossings, crossings_after=after_crossings, step_fraction=fraction)
    if not accepted:
        return {**report, 'status': 'rejected_pose_or_topology_budget'}
    edited = Chem.Mol(mol)
    conf = edited.GetConformer(); conf.Set3D(False)
    for i, point in enumerate(candidate * bond_scale + origin): conf.SetAtomPosition(i, (float(point[0]), float(point[1]), 0.))
    try:
        before = Chem.MolToSmiles(mol, isomericSmiles=True)
        roundtrip = Chem.MolFromMolBlock(Chem.MolToMolBlock(edited), removeHs=False)
        if roundtrip is None or Chem.MolToSmiles(roundtrip, isomericSmiles=True) != before:
            return {**report, 'status': 'rejected_stereochemical_roundtrip'}
    except Exception:
        return {**report, 'status': 'rejected_unverifiable_stereochemistry'}
    destination = mol.GetConformer(); destination.Set3D(False)
    for i in range(count): destination.SetAtomPosition(i, conf.GetAtomPosition(i))
    report.update(accepted=True, elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
    return report


def transfer_source_pose(smiles, reference_mol, *, minimum_coverage=.65):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor, rdFMCS
    from rdkit.Geometry import Point2D
    target = Chem.MolFromSmiles(smiles)
    if target is None or reference_mol is None or not reference_mol.GetNumConformers(): return None
    reference = Chem.Mol(reference_mol)
    try: Chem.SanitizeMol(reference)
    except Exception:
        try: reference.UpdatePropertyCache(strict=False); Chem.GetSymmSSSR(reference)
        except Exception: return None
    xy = np.asarray(reference.GetConformer().GetPositions())[:, :2]
    if not np.isfinite(xy).all(): return None
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in reference.GetBonds()]
    lengths = [np.linalg.norm(xy[a] - xy[b]) for a, b in edges]
    lengths = [value for value in lengths if value > 1e-6]
    if not lengths: return None
    xy = (xy - xy.mean(axis=0)) * (1.5 / np.median(lengths))
    direct = reference.GetSubstructMatch(target)
    if len(direct) == target.GetNumAtoms():
        mapping = list(enumerate(direct))
    else:
        if max(target.GetNumAtoms(), reference.GetNumAtoms()) > 500: return None
        distances = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
        target_edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in target.GetBonds()]
        def consistent(tm, rm):
            placed = dict(zip(tm, rm))
            return all(.75 <= distances[placed[a], placed[b]] <= 2.7 for a, b in target_edges if a in placed and b in placed)
        mapping = []
        modes = [(rdFMCS.BondCompare.CompareOrderExact, True), (rdFMCS.BondCompare.CompareAny, True)]
        from collections import Counter
        if any(len(ring) > 8 for ring in Chem.GetSymmSSSR(target)) and Counter(a.GetAtomicNum() for a in target.GetAtoms()) == Counter(a.GetAtomicNum() for a in reference.GetAtoms()):
            modes.append((rdFMCS.BondCompare.CompareOrderExact, False))
        for bond_comparison, ring_matching in modes:
            parameters = rdFMCS.MCSParameters()
            parameters.Timeout = 1
            parameters.BondTyper = bond_comparison
            parameters.AtomCompareParameters.MatchIsotope = True
            parameters.AtomCompareParameters.MatchFormalCharge = True
            parameters.AtomCompareParameters.RingMatchesRingOnly = ring_matching
            parameters.BondCompareParameters.RingMatchesRingOnly = ring_matching
            parameters.BondCompareParameters.CompleteRingsOnly = ring_matching
            match = rdFMCS.FindMCS([target, reference], parameters)
            if match.canceled or not match.smartsString: continue
            pattern = Chem.MolFromSmarts(match.smartsString)
            pairs = [(tm, rm) for tm in target.GetSubstructMatches(pattern, uniquify=False, maxMatches=100)
                     for rm in reference.GetSubstructMatches(pattern, uniquify=False, maxMatches=100)]
            coverage = minimum_coverage if ring_matching else max(.9, minimum_coverage)
            mapping = next((list(zip(tm, rm)) for tm, rm in pairs
                            if len(tm) >= max(3, target.GetNumAtoms() * coverage) and consistent(tm, rm)), [])
            if mapping: break
        if not mapping: return None
    if len(mapping) == target.GetNumAtoms():
        conf = Chem.Conformer(target.GetNumAtoms()); conf.Set3D(False)
        for ti, ri in mapping: conf.SetAtomPosition(ti, (float(xy[ri, 0]), float(xy[ri, 1]), 0.))
        target.AddConformer(conf)
    else:
        rdDepictor.Compute2DCoords(target, canonOrient=False, coordMap={ti: Point2D(float(xy[ri, 0]), float(xy[ri, 1])) for ti, ri in mapping}, forceRDKit=True, bondLength=1.5)
        points = target.GetConformer()
        if any(np.linalg.norm(np.asarray([points.GetAtomPosition(ti).x, points.GetAtomPosition(ti).y]) - xy[ri]) > 1e-3 for ti, ri in mapping): return None
        mapped = dict(mapping)
        for atom in target.GetAtoms():
            if atom.GetAtomicNum() or atom.GetIdx() in mapped or atom.GetDegree() != 1: continue
            originals = [a for a in reference.GetAtoms() if a.GetAtomicNum() == 0 and a.GetIsotope() == atom.GetIsotope() and a.GetAtomMapNum() == atom.GetAtomMapNum()]
            neighbour = atom.GetNeighbors()[0].GetIdx()
            if len(originals) == 1 and neighbour in mapped:
                origin = xy[mapped[neighbour]]; direction = xy[originals[0].GetIdx()] - origin
                norm = np.linalg.norm(direction)
                if norm > 1e-6:
                    point = origin + direction / norm * 1.5
                    points.SetAtomPosition(atom.GetIdx(), (float(point[0]), float(point[1]), 0.))
    positions = np.asarray(target.GetConformer().GetPositions())[:, :2]
    target_lengths = [np.linalg.norm(positions[b.GetBeginAtomIdx()] - positions[b.GetEndAtomIdx()]) for b in target.GetBonds()]
    if any(value < .75 or value > 2.7 for value in target_lengths): return None
    try:
        roundtrip = Chem.MolFromMolBlock(Chem.MolToMolBlock(target), removeHs=False)
        if roundtrip is None or Chem.MolToSmiles(roundtrip, isomericSmiles=True) != Chem.MolToSmiles(target, isomericSmiles=True): return None
    except Exception: return None
    target.SetProp('_BCIPoseSource', 'exact_source_mapping' if len(mapping) == target.GetNumAtoms() else 'constrained_source_core')
    return target


def trace_source_pose(smiles, positions, image_size, *, attachment=False, scaffold_sites=(), abbreviations=()):
    from rdkit import Chem

    fragment = Chem.MolFromSmiles(smiles)
    if fragment is None or len(Chem.GetMolFrags(fragment)) != 1:
        return None
    attachments = [atom for atom in fragment.GetAtoms() if atom.GetAtomicNum() == 0]
    if attachment:
        if len(attachments) != 1 or attachments[0].GetDegree() != 1:
            return None
    elif scaffold_sites:
        if any(atom.GetDegree() != 1 for atom in attachments):
            return None
        if {f'R{atom.GetIsotope()}' for atom in attachments} != set(scaffold_sites):
            return None
    elif attachments:
        return None
    if not isinstance(positions, list) or len(positions) != fragment.GetNumAtoms():
        return None
    if abbreviations:
        from rdkit.Chem import rdAbbreviations
        import unicodedata

        if not isinstance(abbreviations, list):
            return None
        available = rdAbbreviations.GetDefaultAbbreviations()
        annotated = rdAbbreviations.LabelMolAbbreviations(fragment, available, maxCoverage=1.0)
        matches = {tuple(group.GetAtoms()): group for group in Chem.GetMolSubstanceGroups(annotated)}
        labels = {
            definition.label: {
                unicodedata.normalize('NFKC', label.replace('<sub>', '').replace('</sub>', '')): label
                for label in (definition.label, definition.displayLabel, definition.displayLabelW)
            }
            for definition in available
        }
        hidden = set()
        grouped = set()
        retained = []
        for abbreviation in abbreviations:
            if not isinstance(abbreviation, dict) or not isinstance(abbreviation.get('label'), str):
                return None
            indices = abbreviation.get('atom_indices')
            if not isinstance(indices, list) or not all(type(index) is int for index in indices):
                return None
            group = matches.get(tuple(indices))
            if group is None:
                return None
            display_label = labels[group.GetProp('LABEL')].get(unicodedata.normalize('NFKC', abbreviation['label']))
            if not display_label:
                return None
            if set(indices) & grouped or any(positions[index] is not None for index in indices[1:]):
                return None
            grouped.update(indices)
            hidden.update(indices[1:])
            group.SetProp('LABEL', display_label)
            retained.append(group)
        visible = [point for index, point in enumerate(positions) if index not in hidden]
        if not _valid_trace_coordinates(visible):
            return None
        positions = list(positions)
        for group in retained:
            anchor, *members = group.GetAtoms()
            for member in members:
                positions[member] = positions[anchor]
            Chem.AddMolSubstanceGroup(fragment, group)
    elif not _valid_trace_coordinates(positions):
        return None

    width, height = image_size
    conformer = Chem.Conformer(fragment.GetNumAtoms())
    conformer.Set3D(False)
    for index, (x, y) in enumerate(positions):
        conformer.SetAtomPosition(index, (x * width / 1000, -y * height / 1000, 0.0))
    fragment.AddConformer(conformer)
    if abbreviations:
        return fragment
    return transfer_source_pose(smiles, fragment, minimum_coverage=1.0)


def _valid_trace_coordinates(positions):
    if any(
        not isinstance(point, list) or len(point) != 2
        or any(type(value) not in (int, float) or not 0 <= value <= 1000 for value in point)
        for point in positions
    ):
        return False
    return len({tuple(point) for point in positions}) == len(positions)


def trace_fragment_pose(smiles, positions, image_size):
    return trace_source_pose(smiles, positions, image_size, attachment=True)


def map_fragment_attachment_pose(smiles, reference):
    from rdkit import Chem

    target = Chem.MolFromSmiles(smiles)
    if target is None or reference is None or not reference.GetNumConformers():
        return None
    dummies = [atom for atom in target.GetAtoms() if atom.GetAtomicNum() == 0]
    if len(dummies) != 1 or dummies[0].GetDegree() != 1 or len(Chem.GetMolFrags(target)) != 1:
        return None
    if any(atom.GetAtomicNum() == 0 for atom in reference.GetAtoms()):
        if Chem.MolToSmiles(target) != Chem.MolToSmiles(reference):
            return None
        return transfer_source_pose(smiles, reference, minimum_coverage=1.0)
    dummy = dummies[0].GetIdx()
    anchor = dummies[0].GetNeighbors()[0].GetIdx()
    core = Chem.RWMol(target)
    core.RemoveAtom(dummy)
    match_limit = 256
    matches = reference.GetSubstructMatches(core, useChirality=True, uniquify=False, maxMatches=match_limit)
    if len(matches) == match_limit:
        return None
    attachment_mappings = {}
    for match in matches:
        external = [
            (index, neighbor.GetIdx()) for index in match
            for neighbor in reference.GetAtomWithIdx(index).GetNeighbors()
            if neighbor.GetIdx() not in match
        ]
        if len(external) == 1 and external[0][0] == match[anchor - (anchor > dummy)]:
            attachment_mappings.setdefault(external[0], match)
    if len(attachment_mappings) != 1:
        return None
    (_, endpoint), match = next(iter(attachment_mappings.items()))
    source_coordinates = reference.GetConformer()
    coordinates = Chem.Conformer(target.GetNumAtoms())
    coordinates.Set3D(False)
    for index in range(target.GetNumAtoms()):
        original = endpoint if index == dummy else match[index - (index > dummy)]
        coordinates.SetAtomPosition(index, source_coordinates.GetAtomPosition(original))
    target.AddConformer(coordinates, assignId=True)
    return transfer_source_pose(smiles, target, minimum_coverage=1.0)


_source_coordinate_cache = {}
_source_coordinate_lock = threading.RLock()


def _aligned_molblock(smiles, molblock):
    from rdkit import Chem
    from utils.pose_preserving_render import mol_from_molblock_tolerant

    reference = mol_from_molblock_tolerant(molblock)
    target = Chem.MolFromSmiles(smiles)
    if reference is None or target is None or Chem.MolToSmiles(target) != Chem.MolToSmiles(reference):
        return None
    aligned = transfer_source_pose(smiles, reference, minimum_coverage=1.0)
    return Chem.MolToMolBlock(aligned) if aligned is not None else None


def recover_source_coordinates(smiles, image_path, molblock=None):
    import hashlib
    from pathlib import Path

    if molblock:
        try:
            if aligned := _aligned_molblock(smiles, molblock):
                return aligned
        except (ValueError, RuntimeError, TypeError):
            pass
    digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
    key = (smiles, digest)
    with _source_coordinate_lock:
        if key in _source_coordinate_cache: return _source_coordinate_cache[key]
        try:
            from utils.structure_recognition import _load_molnextr, extract_molblock
            model = _load_molnextr()
            prediction = model.predict_image_files([str(image_path)], return_atoms_bonds=True, return_confidence=False, batch_size=1, beam_size=1, n_best=1)[0]
            result = _aligned_molblock(smiles, extract_molblock(prediction))
        except Exception:
            result = None
        if len(_source_coordinate_cache) >= 64: _source_coordinate_cache.pop(next(iter(_source_coordinate_cache)))
        _source_coordinate_cache[key] = result
        return result
