from rdkit import Chem


def repeat_cut_candidates(mol: Chem.Mol) -> set[frozenset[int]]:
    adjacency = [[] for _ in mol.GetAtoms()]
    endpoints = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        index = len(endpoints)
        adjacency[begin].append((end, index))
        adjacency[end].append((begin, index))
        endpoints.append((begin, end))

    candidates = set()
    for fragment in Chem.GetMolFrags(mol):
        edges = sorted({edge for atom in fragment for _, edge in adjacency[atom]})
        if len(edges) > 96:
            continue
        for removed in (-1, *edges):
            entered = {}
            visits = []
            bridges = []

            def visit(atom, parent):
                start = len(visits)
                entered[atom] = start
                visits.append(atom)
                low = start
                for neighbor, edge in adjacency[atom]:
                    if edge == parent or edge == removed:
                        continue
                    if neighbor in entered:
                        low = min(low, entered[neighbor])
                    else:
                        child = len(visits)
                        child_low = visit(neighbor, edge)
                        low = min(low, child_low)
                        if child_low <= start or edge <= removed:
                            continue
                        bridges.append((child, len(visits)))
                return low

            for root in fragment:
                if root in entered:
                    continue
                begin_component = len(visits)
                bridges.clear()
                visit(root, -1)
                component = frozenset(visits[begin_component:])
                for begin_side, end_side in bridges:
                    side = frozenset(visits[begin_side:end_side])
                    for candidate in (side, component - side):
                        if removed == -1:
                            candidates.add(candidate)
                        else:
                            begin, end = endpoints[removed]
                            if (begin in candidate) != (end in candidate):
                                candidates.add(candidate)
    return candidates
