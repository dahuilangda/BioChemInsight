from __future__ import annotations

import json
import re
from typing import Any

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_WS_RE = re.compile(r"\s+")
_CAND_RE = re.compile(r"[\[\]A-Za-z0-9@+\-=\(\)#%/\\\.]{15,}")


def _clean_candidate(text: str) -> str:
    text = text.replace("\\n", " ")
    return _WS_RE.sub("", text)


def candidates_from_markdown(markdown: str) -> list[str]:
    out, seen = [], set()
    for row_match in re.finditer(r"<tr>(.*?)</tr>", markdown, re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row_match.group(1), re.S)
        for cell in cells[1:]:
            text = _clean_candidate(re.sub(r"<[^>]+>", "", cell))
            for cand in _CAND_RE.findall(text):
                if cand not in seen and "(=O)" in cand:
                    seen.add(cand)
                    out.append(cand)
    return out


def candidates_via_llm(candidates: list[str], context: str) -> list[str]:
    if not candidates:
        return []
    try:
        from constants import (LLM_OPENAI_COMPATIBLE_MODEL_KEY,
                               LLM_OPENAI_COMPATIBLE_MODEL_NAME,
                               LLM_OPENAI_COMPATIBLE_MODEL_URL)
        from openai import OpenAI
        client = OpenAI(api_key=LLM_OPENAI_COMPATIBLE_MODEL_KEY,
                        base_url=LLM_OPENAI_COMPATIBLE_MODEL_URL)
        reply = client.chat.completions.create(
            model=LLM_OPENAI_COMPATIBLE_MODEL_NAME,
            messages=[{"role": "system",
                       "content": "You repair OCR-damaged SMILES strings "
                                  "for peptide compounds. For each input, "
                                  'output {"in": ..., "out": "<repaired '
                                  'SMILES or empty>"}; never invent atoms '
                                  "that are not evidenced by the input. "
                                  "Output a JSON array only."},
                      {"role": "user",
                       "content": json.dumps(candidates[:8])
                       + (f"\nContext: {context}" if context else "")}],
            temperature=0, timeout=120)
        items = json.loads(_json_block(reply.choices[0].message.content))
        repaired = []
        for item in items if isinstance(items, list) else []:
            smiles = str(item.get("out", "")).strip()
            if smiles and Chem.MolFromSmiles(smiles) is not None:
                repaired.append(smiles)
        return repaired
    except Exception:
        return []


def _json_block(text: str):
    m = re.search(r"\[.*\]", text or "", re.S)
    return m.group(0) if m else "[]"


def validate_declared_mass(candidate: str, declared_mass: float | None,
                        tolerance: float = 0.8) -> dict:
    verdict = {"candidate": candidate[:80], "parsed": False, "ok": False,
               "delta": None, "convention": None}
    mol = Chem.MolFromSmiles(candidate)
    if mol is None:
        return verdict
    verdict["parsed"] = True
    if declared_mass is None:
        return verdict
    from rdkit.Chem import Descriptors
    exact = Descriptors.ExactMolWt(mol)
    avg = Descriptors.MolWt(mol)
    declared = float(declared_mass)
    for convention, mass in (("mono", exact), ("avg", avg)):
        if abs(mass - declared) <= tolerance:
            verdict.update({"ok": True, "delta": round(mass - declared, 4),
                            "convention": convention,
                            "smiles": Chem.MolToSmiles(mol)})
            return verdict
    verdict["delta"] = round(exact - declared, 4)
    return verdict


def extract_verified_smiles(markdown: str, declared_masses: list[float],
                            routes: tuple[str, ...] = ("paddle",),
                            llm_context: str = "") -> dict:
    stats: dict[str, dict] = {}
    verified: dict[float, str] = {}
    pool: list[str] = []
    if "paddle" in routes:
        cands = candidates_from_markdown(markdown)
        stats["paddle"] = {"candidates": len(cands)}
        pool.extend(cands)
    if "llm" in routes:
        cands = candidates_from_markdown(markdown)
        repaired = candidates_via_llm(cands[:8], llm_context)
        stats["llm"] = {"candidates": len(repaired)}
        pool.extend(repaired)
    parsed = 0
    for cand in pool:
        for declared in declared_masses:
            v = validate_declared_mass(cand, declared)
            parsed += v["parsed"]
            if v["ok"] and declared not in verified:
                verified[declared] = Chem.MolToSmiles(
                    Chem.MolFromSmiles(cand))
                for route, st in stats.items():
                    st.setdefault("verified", 0)
                    st["verified"] += 1
    total = {"parsed": parsed}
    return {"verified": verified, "stats": stats, "total_parsed": parsed,
            "candidates_tried": len(pool)}


def candidates_from_json_rows(rows: list[dict]) -> list[tuple[str, float | None]]:
    out = []
    for row in rows:
        cand = re.sub(r"\s+", "", str(row.get("smiles_reading", "")))
        if cand:
            out.append((cand, row.get("mw")))
    return out
