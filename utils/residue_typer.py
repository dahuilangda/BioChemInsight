from __future__ import annotations

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


def smiles_to_sequence(smiles: str) -> tuple[list[str], bool, str]:
    from peptidecore import PeptideError, decompose_smiles

    try:
        result = decompose_smiles(smiles)
    except PeptideError as exc:
        return [], False, str(exc)
    if result.status != "resolved":
        return [], False, f"decomposition {result.status}"
    chains = [chain for record in result.records for chain in record.graph.chains]
    if len(chains) != 1:
        return [], False, f"{len(chains)} chains found"
    return list(chains[0].monomers), True, ""


def compare_with_anchor(smiles: str, anchor_codes: list[str]) -> dict:
    got, ok, detail = smiles_to_sequence(smiles)
    if not ok:
        return {"ok": False, "detail": detail}
    n, a = len(got), len(anchor_codes)
    best = None
    for shift in range(n):
        rot = [got[(shift + j) % n] for j in range(n)]
        matches = sum(1 for j in range(min(n, a)) if rot[j] == anchor_codes[j % a])
        score = matches - abs(n - a)
        if best is None or score > best[0]:
            best = (score, shift, matches)
    _, shift, matches = best
    aligned = [got[(shift + j) % got.__len__()] for j in range(len(got))]
    diffs = []
    for j in range(max(len(aligned), len(anchor_codes))):
        d = aligned[j % len(aligned)] if j < len(aligned) else "(missing)"
        r = anchor_codes[j % len(anchor_codes)] if anchor_codes else "(none)"
        if d != r:
            diffs.append({"position": j + 1, "decoded": d, "anchor": r})
    agree = len(aligned) == len(anchor_codes) and not diffs
    return {"ok": True, "decoded_residues": aligned, "anchor_residues": anchor_codes,
            "residue_count_match": len(aligned) == len(anchor_codes),
            "matched_positions": matches, "diffs": diffs,
            "agree": agree}
