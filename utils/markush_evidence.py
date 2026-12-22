def fragment_sources(assembly, candidates_by_ref):
    sources = []
    positions = assembly.get("variable_positions") or []
    refs = assembly.get("fragment_refs") or []
    for index, ref in enumerate(refs):
        position = positions[index] if len(positions) == len(refs) else f"Fragment {index + 1}"
        candidate = candidates_by_ref.get(ref) or {}
        text = candidate.get("text_evidence") or candidate.get("markush_cell") or {}
        sources.append({
            "ref": ref,
            "position": position,
            "page": candidate.get("page"),
            "box": candidate.get("source_box"),
            "box_path": candidate.get("box_coords_file"),
            "image_path": candidate.get("segment_file") or candidate.get("image_file"),
            "source_text": text.get("substituent_text"),
        })
    for item in assembly.get("text_default_assignments") or ():
        position = item["variable"]
        regions = item.get("source_regions") or []
        pages = item.get("source_pages") or []
        for region in regions or [{"page": page} for page in pages] or [{}]:
            sources.append({
                "ref": f"text:{position}",
                "position": position,
                "page": region.get("page"),
                "box": region.get("box"),
                "source_text": item.get("substituent_text"),
                "smiles": item.get("smiles"),
            })
    return sorted(sources, key=lambda source: source["position"])


def validate_fragment_columns(assignments):
    from collections import defaultdict
    from statistics import median

    columns = defaultdict(list)
    for item in assignments:
        if item.get("compound_id") and item.get("source_box"):
            columns[item["variable_position"]].append(item)
    for items in columns.values():
        if len(items) < 4:
            continue
        boxes = [item["source_box"] for item in items]
        center = median((left + right) / 2 for left, _, right, _ in boxes)
        margin = median(right - left for left, _, right, _ in boxes) / 2
        outside = [item for item, (left, _, right, _) in zip(items, boxes)
                   if not left - margin <= center <= right + margin]
        if len(outside) <= len(items) / 4:
            for item in outside:
                del item["source_box"]
