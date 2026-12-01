def fragment_sources(assembly, candidates_by_ref, relationship=None):
    sources = []
    for position, ref in zip(assembly.get("variable_positions") or (), assembly.get("fragment_refs") or (), strict=True):
        candidate = candidates_by_ref.get(ref)
        if not candidate:
            continue
        sources.append({
            "ref": ref,
            "position": position,
            "page": candidate.get("page"),
            "box_path": candidate.get("box_coords_file"),
            "image_path": candidate.get("segment_file") or candidate.get("image_file"),
            "source_text": (candidate.get("text_evidence") or {}).get("substituent_text"),
        })
    recorded_defaults = {
        item["variable"]: item for item in (relationship or {}).get("text_default_assignments") or ()
    }
    for item in assembly.get("text_default_assignments") or ():
        position = item["variable"]
        recorded = recorded_defaults.get(position, {})
        pages = item.get("source_pages") or recorded.get("source_pages") or []
        sources.append({
            "ref": f"text:{position}",
            "position": position,
            "page": pages[0] if pages else (assembly.get("table_assignment_evidence") or {}).get("source_page"),
            "source_pages": pages,
            "source_text": item.get("substituent_text"),
            "smiles": item.get("smiles") or recorded.get("smiles"),
        })
    return sorted(sources, key=lambda source: source["position"])


def fragment_source_key(compound_id, scaffold_ref, fragment_refs):
    return str(compound_id or "").strip(), scaffold_ref, tuple(ref for ref in fragment_refs if ref)


def recorded_fragment_sources(relationships):
    sources = {}
    for entry in relationships:
        candidates = {
            candidate["ref"]: candidate for candidate in entry.get("structure_candidates") or []
            if candidate.get("ref")
        }
        plan = entry.get("plan") or {}
        relationships_by_id = {
            relationship["record_id"]: relationship for relationship in plan.get("relationships") or ()
            if relationship.get("record_id")
        }
        for assembly in plan.get("assembly_candidates") or []:
            if assembly.get("assembly_status") == "assembled":
                key = fragment_source_key(
                    assembly.get("compound_id"), assembly.get("scaffold_ref"), assembly.get("fragment_refs") or (),
                )
                sources[key] = fragment_sources(assembly, candidates, relationships_by_id.get(assembly.get("record_id")))
    return sources
