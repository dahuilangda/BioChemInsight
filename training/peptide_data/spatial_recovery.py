from training.molsight_visible.model import decode_visible


def decode_with_carbon_hydrogen_recovery(points, states, *, baseline=None):
    if baseline is None:
        baseline = decode_visible(points, states)
    if baseline.get("error_code") != "chemical_validation_failed" or baseline.get("group_expansions"):
        return baseline
    graph = baseline.get("raw_graph", {})
    atoms, edges = graph.get("atoms", []), graph.get("edges", [])
    if len(atoms) != points.shape[1]:
        return baseline
    valences = [0] * len(atoms)
    aromatic = set()
    for edge in edges:
        for index in (edge["first"], edge["second"]):
            if edge["kind"] == 4:
                aromatic.add(index)
            else:
                valences[index] += edge["kind"]
    candidates = []
    for index, atom in enumerate(atoms):
        hydrogens = atom["explicit_h"]
        if (
            atom["symbol"] == "C"
            and not (atom["charge"] or atom["radical_electrons"] or atom["aromatic"])
            and index not in aromatic
            and hydrogens > 0
            and valences[index] <= 4
            and valences[index] + hydrogens == 5
        ):
            candidates.append((index, hydrogens))
    if len(candidates) != 1:
        return baseline
    index, hydrogens = candidates[0]
    revised = states["hydrogens"].clone()
    revised[0, index].fill_(-40)
    revised[0, index, hydrogens - 1] = 40
    recovered = decode_visible(points, {**states, "hydrogens": revised})
    if not recovered.get("parse_success"):
        return baseline
    return {**recovered, "hydrogen_recovery": {"atom": index, "before": hydrogens, "after": hydrogens - 1}}


def predict_visible_with_hydrogen_candidate(model, image):
    encoded = model.encode(image)
    try:
        points, scores = model.head.peaks(encoded)
        if not points.shape[1]:
            raise ValueError("No predicted visible units")
        states = model.head.read(encoded, points, image.shape[-1])
        baseline = decode_visible(points, states)
        recovered = decode_with_carbon_hydrogen_recovery(points, states, baseline=baseline)
    except ValueError as error:
        return {
            "parse_success": False, "smiles": None, "error": str(error),
            "predicted_count": getattr(error, "count", None),
        }, None
    metadata = {
        "predicted_count": points.shape[1],
        "points": points[0].float().cpu().tolist(),
        "elements": states["elements"][0].argmax(-1).cpu().tolist(),
        "aliases": states["aliases"][0].argmax(-1).cpu().tolist(),
        "atom_scores": scores.cpu().tolist(),
    }
    return baseline | metadata, recovered | metadata if recovered.get("hydrogen_recovery") else None


def recover_visible(head, encoded, peaks, scores, image_size, attempts):
    if attempts <= 0 or peaks.shape[1] <= 1:
        return None
    choices = {}
    for index in scores.argsort(stable=True)[:attempts].tolist():
        kept = list(range(peaks.shape[1]))
        kept.pop(index)
        points = peaks[:, kept]
        candidate = decode_visible(points, head.read(encoded, points, image_size))
        if candidate["parse_success"]:
            choices[candidate["smiles"]] = candidate
            if len(choices) > 1:
                return None
    return next(iter(choices.values()), None)


def decode_with_recovery(head, encoded, image_size, attempts):
    try:
        peaks, scores = head.peaks(encoded)
        count = peaks.shape[1]
        baseline = (
            decode_visible(peaks, head.read(encoded, peaks, image_size))
            if count
            else {}
        )
    except ValueError as error:
        return None, getattr(error, "count", None) or 0, {}, None
    recovered = (
        None
        if baseline.get("parse_success")
        else recover_visible(head, encoded, peaks, scores, image_size, attempts)
    )
    return peaks, count, baseline, recovered
