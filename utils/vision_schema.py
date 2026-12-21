def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _array(items):
    return {"type": "array", "items": items}


def measurement_schema(window, *, include_page, assays):
    text = {"type": "string"}
    axes = [*window.get("rows", {}), *window.get("columns", {})]
    grid = {"enum": axes + ([""] if include_page else []), "type": "string"}
    column = _object(
        grid=grid, endpoint=text, target=text, unit=text,
        source_kind={"type": "string", "enum": ["experimental", "predicted", "calculated", "unknown"]},
        conditions=text, header_evidence=text,
        **({"assay": {"type": "string", "enum": ["", *assays]}} if assays else {}),
    )
    box = {"type": ["array", "null"], "minItems": 4, "maxItems": 4,
           "items": {"type": "integer", "minimum": 0, "maximum": 1000}}
    row = _object(
        grid=grid, compound_id=text, values=_array({"type": ["string", "null"]}),
        **({"source_boxes": _array(box), "row_evidence": text} if include_page else {}),
        sequence_ref=text, sequence_reference_evidence=text,
    )
    table = _object(caption=text, notes=_array(text), columns=_array(column), rows=_array(row))
    return _object(tables=_array(table), gaps=_array(text), no_result_evidence=text)


def markush_schema():
    assignment = _object(
        variable={"type": "string", "minLength": 1},
        substituent_text={"type": "string", "minLength": 1},
        compound_id={"type": ["string", "null"]},
        source_box={"type": ["array", "null"], "minItems": 4, "maxItems": 4,
                    "items": {"type": "integer", "minimum": 0, "maximum": 1000}},
    )
    return _object(assignments=_array(assignment), none_visible={"type": "boolean"})


def structure_schemas():
    text = {"type": "string"}
    confidence = {"type": "string", "enum": ["low", "medium", "high"]}
    review = dict(consistent={"type": "boolean"}, confidence=confidence, issues=_array(text), evidence=text)
    point = {"type": "array", "minItems": 2, "maxItems": 2,
             "items": {"type": "number", "minimum": 0, "maximum": 1000}}
    pair = _object(fragment_label=text, r_position=text, evidence=text)
    return {
        "pair_fragments_with_scaffold": _object(pairs=_array(pair), unpaired_fragment_labels=_array(text),
                                                 confidence=confidence, evidence=text),
        "read_fragment_smiles": _object(smiles=text, atom_positions=_array(point),
                                        confidence=confidence, evidence=text),
        "review_structure_confidence": _object(**review),
        "review_structure_confidence_batch": _object(results=_array(_object(label=text, **review))),
        "read_markush_definitions_from_page": markush_schema(),
    }


STRUCTURE_SCHEMAS = structure_schemas()
