def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _array(items):
    return {"type": "array", "items": items}


def measurement_schema(kind, *, assays):
    text = {"type": "string"}
    unit = {"type": "string", "description": "Unit of measure the source prints for the values; empty when the values are categories such as letter grades"}
    index = {"type": "integer", "minimum": 0}
    address = {"ocr_column": index} if kind == "table" else {"source_block": index}
    column = _object(
        **address, endpoint=text, target=text, unit=unit,
        source_kind={"type": "string", "enum": ["experimental", "predicted", "calculated", "unknown"]},
        conditions=text, header_evidence=text,
        **({"assay": {"type": "string", "enum": ["", *assays]}} if assays else {}),
    )
    row_address = {"ocr_row": index} if kind == "table" else {"source_block": index}
    cell = _object(value={"type": ["string", "null"]}, printed=text)
    row = _object(**row_address, compound_id=text, values=_array(cell),
                  sequence_ref=text, sequence_reference_evidence=text, parameter=text)
    if kind == 'table':
        table = _object(subject_axis={'type': 'string', 'enum': ['rows', 'columns']}, caption=text, notes=_array(text),
                        columns=_array(column), rows=_array(row),
                        continued_header={'type': 'string', 'description': 'Heading the continued table prints above its identifiers when this block repeats none; else empty'})
    else:
        table = _object(caption=text, notes=_array(text), columns=_array(column), rows=_array(row))
    excluded = _object(header_evidence=text, reason=text)
    return _object(tables=_array(table), excluded=_array(excluded), gaps=_array(text), no_result_evidence=text)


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
