from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from rdkit import Chem
import torch
from torch.nn import functional as F


def load_stereo_head(path: str, checkpoint: str, edge_head: torch.nn.Module) -> torch.nn.Module:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    digest = sha256()
    with Path(checkpoint).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if artifact.get("base_checkpoint_sha256") != digest.hexdigest():
        raise ValueError("Stereo head base checkpoint does not match")
    head = deepcopy(edge_head).eval()
    head.load_state_dict(artifact["state_dict"], strict=True)
    return head


def propose_stereo(head: torch.nn.Module, hidden: torch.Tensor, edges: list[list[int]]):
    pairs = [(i, j) for i, row in enumerate(edges) for j in range(i + 1, len(row)) if row[j] == 1]
    if not pairs:
        return None
    first, last = torch.tensor(pairs, device=hidden.device).T
    projection, activation, classifier = head.mlp
    left_weight, right_weight = projection.weight.split(hidden.shape[-1], dim=1)
    left = F.linear(hidden, left_weight, projection.bias)
    right = F.linear(hidden, right_weight)
    forward = classifier(activation(left[first] + right[last])).softmax(dim=-1)
    reverse = classifier(activation(left[last] + right[first])).softmax(dim=-1)
    probabilities = (forward + reverse[:, [0, 1, 2, 3, 4, 6, 5]]) / 2
    scores, kinds = probabilities.max(dim=-1)
    updates = [(i, j, kind, score) for (i, j), kind, score in zip(pairs, kinds.tolist(), scores.tolist())
               if kind in (5, 6)]
    if not updates:
        return None
    candidate = [row.copy() for row in edges]
    confidence = {}
    for i, j, kind, score in updates:
        candidate[i][j], candidate[j][i] = kind, 11 - kind
        confidence[i, j] = score
    return candidate, confidence


def accepts_stereo_extension(baseline: str, proposal: str) -> bool:
    if not baseline or not proposal or baseline == proposal or "|" in baseline or "|" in proposal:
        return False
    if "<invalid>" in (baseline, proposal):
        return False
    reference, candidate = Chem.MolFromSmiles(baseline), Chem.MolFromSmiles(proposal)
    if reference is None or candidate is None or any(atom.GetAtomicNum() == 0 for atom in reference.GetAtoms()):
        return False
    reference_graph, candidate_graph = Chem.Mol(reference), Chem.Mol(candidate)
    Chem.RemoveStereochemistry(reference_graph)
    Chem.RemoveStereochemistry(candidate_graph)
    return (
        Chem.MolToSmiles(reference_graph) == Chem.MolToSmiles(candidate_graph)
        and candidate.HasSubstructMatch(reference, useChirality=True)
    )


def chartok_stereo_extension(baseline: str, molblock: str, decoded: str) -> tuple[str, str] | None:
    proposal = decoded.removeprefix("<sos>")
    if "@" not in proposal or "@" in baseline or not molblock:
        return None
    if not accepts_stereo_extension(baseline, proposal):
        return None
    source = Chem.MolFromMolBlock(molblock, sanitize=False, removeHs=False)
    candidate = Chem.MolFromSmiles(proposal)
    if source is None or candidate is None or not source.GetNumConformers():
        return None
    if not any(atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for atom in candidate.GetAtoms()):
        return None
    if source.GetNumAtoms() != candidate.GetNumAtoms() or source.GetNumBonds() != candidate.GetNumBonds():
        return None
    if Chem.GetMolSubstanceGroups(source) or any(
        atom.GetAtomicNum() == 0 or atom.HasProp("molFileAlias") for atom in source.GetAtoms()
    ):
        return None
    params = Chem.AdjustQueryParameters.NoAdjustments()
    params.makeBondsGeneric = True
    query = Chem.AdjustQueryProperties(source, params)
    atom_map = candidate.GetSubstructMatch(query)
    if not atom_map:
        return None
    candidate = Chem.RenumberAtoms(candidate, atom_map)
    candidate.AddConformer(Chem.Conformer(source.GetConformer()))
    block = Chem.MolToMolBlock(candidate)
    readback = Chem.MolFromMolBlock(block, removeHs=False)
    smiles = Chem.MolToSmiles(candidate)
    if readback is None or Chem.MolToSmiles(readback) != smiles:
        return None
    return smiles, block
