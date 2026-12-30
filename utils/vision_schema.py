def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _array(items):
    return {"type": "array", "items": items}


def measurement_schema(window, *, include_page, assays, anchor_count=0):
    text = {"type": "string"}
    axes = [*window.get("rows", {}), *window.get("columns", {})]
    grid = {"enum": axes + ([""] if include_page else []), "type": "string"}
    column = _object(
        grid=grid, endpoint=text, target=text, unit=text,
        source_kind={"type": "string", "enum": ["experimental", "predicted", "calculated", "unknown"]},
        conditions=text, header_evidence=text,
        **({"assay": {"type": "string", "enum": ["", *assays]}} if assays else {}),
    )
    value = {"type": ["string", "null"]}
    extra = {}
    if include_page:
        extra = {"row_evidence": text, "parameter": text}
        address = {"type": ["integer", "null"], "minimum": 1, "maximum": anchor_count} if anchor_count else {"type": "null"}
        value = _object(value=value, source_id=address)
    row = _object(
        grid=grid, compound_id=text, values=_array(value), **extra,
        sequence_ref=text, sequence_reference_evidence=text,
    )
    table = _object(caption=text, notes=_array(text), columns=_array(column), rows=_array(row))
    return _object(tables=_array(table), gaps=_array(text), no_result_evidence=text)


def measurement_review_schema(cell_ids):
    text = {"type": "string"}
    return _object(
        records=_array(_object(
            cell_id={"type": "string", "enum": cell_ids},
            supported={"type": "boolean"},
            field={"type": "string", "enum": ["value", "unit", "endpoint", "target", "conditions", "subject", ""]},
            printed=text,
            issue=text,
            evidence=_array(text),
        )),
        omissions=_array(_object(subject=text, value=text, endpoint=text, evidence=_array(text))),
    )


def markush_schema(anchor_count=None):
    assignment = _object(
        variable={"type": "string", "minLength": 1},
        substituent_text={"type": "string", "minLength": 1},
        compound_id={"type": ["string", "null"]},
        source_id={"type": ["integer", "null"], "minimum": 1,
                   **({"maximum": anchor_count} if anchor_count else {})},
    )
    return _object(assignments=_array(assignment), none_visible={"type": "boolean"})


def structure_schemas():
    text = {"type": "string"}
    confidence = {"type": "string", "enum": ["low", "medium", "high"]}
    review = dict(consistent={"type": "boolean"}, confidence=confidence, issues=_array(text), evidence=text)
    point = {"type": "array", "minItems": 2, "maxItems": 2,
             "items": {"type": "number", "minimum": 0, "maximum": 1000}}
    pair = _object(fragment_label=text, r_position=text, evidence=text)
    identifier = {"type": "string", "enum": ["drawing", "heading", "none", "unresolved"]}
    observation = _object(
        subject_id=text, endpoint=text, target=text, unit=text, value=text, evidence=text,
        source_kind={"type": "string", "enum": ["experimental", "predicted", "calculated", "unknown"]},
        source_id={"type": "integer", "minimum": 1},
    )
    return {
        "local_structure_evidence": _object(
            compound_id=text, identifier_source=identifier, name=text, name_source=identifier,
            annotation_text=text, confidence=confidence, observations=_array(observation), gap=text,
        ),
        "pair_fragments_with_scaffold": _object(pairs=_array(pair), unpaired_fragment_labels=_array(text),
                                                 confidence=confidence, evidence=text),
        "read_fragment_smiles": _object(smiles=text, atom_positions=_array(point),
                                        confidence=confidence, evidence=text),
        "review_structure_confidence": _object(**review),
        "review_structure_confidence_batch": _object(results=_array(_object(label=text, **review))),
        "read_markush_definitions_from_page": markush_schema(),
    }


STRUCTURE_SCHEMAS = structure_schemas()
