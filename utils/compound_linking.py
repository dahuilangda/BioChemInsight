from __future__ import annotations

import re

from utils.subject_identity import SUBJECT, assign_subjects

SUPPORTED = "__structure_id_supported"


def source_pages(*rows):
    return {int(number) for row in rows for key, value in row.items() if key.endswith("__source_page")
            for number in re.findall(r"\d+", str(value or ""))}


def unlinked_compounds(structures, assays):
    from utils.compound_id_utils import is_assay_subject_structure

    assign_subjects(structures, assays)
    subjects = {row.get(SUBJECT) for row in structures}
    measured = {row.get(SUBJECT) for row in assays}
    loose = [row for row in assays if row.get(SUBJECT) not in subjects]
    bare = [row for row in structures if is_assay_subject_structure(row) and row.get(SUBJECT) not in measured]
    return loose, bare


def printed_label(row):
    return str(row.get("USER_ORIGINAL_SAMPLE_ID") or row.get("COMPOUND_ID") or "").strip()


def match_unlinked_compounds(pdf_file, output_dir, structures, assays, lang, *, audit_path=None, check_cancel=None):
    from utils.assay_context import load_page_text, save_page_text
    from utils.compound_id_utils import assay_subject_ids
    from utils.llm_utils import verify_compound_id_assignments

    loose, bare = unlinked_compounds(structures, assays)
    groups: dict[str, list[dict]] = {}
    for row in loose:
        groups.setdefault(printed_label(row), []).append(row)
    summary = {"matched": [], "unmatched": [], "structures_without_assay": sorted({str(row.get("COMPOUND_ID") or "") for row in bare})}
    allowlist = assay_subject_ids(structures)
    if not groups or not allowlist:
        return summary
    pages = sorted(source_pages(*loose) | {int(row["PAGE_NUM"]) for row in bare if str(row.get("PAGE_NUM") or "").isdigit()})
    text = load_page_text(output_dir)
    missing = [page for page in pages if not text.get(str(page), "").strip()]
    if missing:
        from pipeline import load_assay_name_sources

        text.update({str(page): markdown for page, markdown in load_assay_name_sources(
            pdf_file, missing, str(output_dir), lang, check_cancel=check_cancel).items()})
        save_page_text(output_dir, text)
    content = "\n\n".join(f"[PDF page {page}]\n{text.get(str(page), '')}" for page in pages)
    payload = {
        label: {"source_pages": sorted(source_pages(*rows)),
                "values": {key: value for key, value in rows[0].items() if "__" not in key and not key.isupper()}}
        for label, rows in groups.items()
    }
    verified = verify_compound_id_assignments(content, allowlist, payload, audit_path=audit_path,
                                              metadata={"source_task": "match_unlinked_compounds"}, ask_agent=True)
    decisions = {}
    for canonical, entry in verified.items():
        match = entry.get("assay_match") or {}
        decisions[str(match.get("printed_compound_id"))] = (canonical, match.get("structure_id_supported") is True)
    for label, rows in groups.items():
        canonical, supported = decisions.get(label, (label, False))
        for row in rows:
            for key in list(row):
                if key.endswith(SUPPORTED):
                    if supported:
                        del row[key]
                    else:
                        row[key] = "false"
            if supported:
                row["COMPOUND_ID"] = canonical
        summary["matched" if supported else "unmatched"].append(canonical if supported else label)
    loose, bare = unlinked_compounds(structures, assays)
    summary["unmatched"] = sorted({printed_label(row) for row in loose})
    summary["structures_without_assay"] = sorted({str(row.get("COMPOUND_ID") or "") for row in bare})
    return summary
