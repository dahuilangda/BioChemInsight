from collections.abc import Sequence
from pathlib import Path

import torch
from rdkit import Chem
from torch import nn

from .prepared import file_hash


def load_direction_head(artifact: Path, backbone: Path, *, device: torch.device) -> nn.Module:
    bundle = torch.load(artifact, map_location="cpu", weights_only=True)
    if bundle["checkpoint_sha256"] != file_hash(backbone):
        raise ValueError("Direction head requires its matching backbone")
    state = bundle["head"]
    width, endpoints = state["1.weight"].shape
    head = nn.Sequential(nn.Flatten(), nn.Linear(endpoints, width), nn.GELU(), nn.Linear(width, 3))
    head.load_state_dict(state)
    return head.eval().to(device)


def predict_bond_directions(
    head: nn.Module, hidden: torch.Tensor, atom_indices: Sequence[int], smiles: str
) -> list[tuple[int, int, tuple[float, ...]]]:
    molecule = Chem.MolFromSmiles(smiles) if smiles else None
    if molecule is None or molecule.GetNumAtoms() != len(atom_indices):
        return []
    pairs = sorted(
        tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        for bond in molecule.GetBonds()
        if bond.GetBondType() == Chem.BondType.SINGLE
    )
    if not pairs:
        return []
    if min(atom_indices) < 0 or max(atom_indices) >= len(hidden):
        raise ValueError("Direction head atom indices are outside the decoded sequence")
    first, second = torch.as_tensor(pairs, device=hidden.device).T
    states = hidden[torch.as_tensor(atom_indices, device=hidden.device)]
    inputs = torch.stack((states[first], states[second]), dim=1)
    logits = (head(inputs) + head(inputs.flip(1))[:, [0, 2, 1]]) / 2
    return [
        (a, b, tuple(values))
        for (a, b), values in zip(pairs, logits.float().softmax(-1).tolist(), strict=True)
    ]
