from __future__ import annotations


def _from_another_table(previous, value):
    if not isinstance(previous, dict) or not isinstance(value, dict):
        return False
    before, after = previous.get('assay_match') or {}, value.get('assay_match') or {}
    if not before.get('visual_table_caption') or not after.get('visual_table_caption'):
        return False
    return previous.get('value') != value.get('value') and (
        before.get('visual_table_caption') != after.get('visual_table_caption')
        or before.get('visual_page') != after.get('visual_page'))


def _table_observation(assay_name, value, caption=''):
    match = value.get('assay_match') or {}
    qualifier = str(match.get('visual_parameter') or '').strip() or caption
    return {
        'column': f'{assay_name} · {qualifier}' if qualifier else assay_name,
        'qualifier': qualifier,
        'conditions': caption,
        'value': value.get('value', ''),
        'unit': value.get('unit', ''),
        'endpoint': value.get('endpoint', ''),
        'target': value.get('target', ''),
        'source_kind': value.get('source_kind', ''),
        'page': match.get('visual_page'),
        'table_index': match.get('visual_table_index'),
        'source_block': match.get('visual_source_block'),
        'table_caption': match.get('visual_table_caption') or '',
        'source_cell': match.get('visual_source_cell'),
        'ocr_cell': match.get('visual_ocr_cell'),
        'header_evidence': match.get('visual_header', ''),
        'evidence': match.get('visual_row', ''),
    }


def merge_assay_results(target, incoming):
    for subject, value in incoming.items():
        previous = target.get(subject)
        if isinstance(previous, dict) and isinstance(value, dict):
            before = previous.get('assay_match') or {}
            after = value.get('assay_match') or {}
            if before.get('visual_source_cell') and after.get('visual_source_cell') and not _from_another_table(previous, value):
                name = before.get('best_requested_assay')
                if name and name == after.get('best_requested_assay'):
                    existing = previous.get('condition_observations') or [_table_observation(name, previous)]
                    incoming_cells = value.get('condition_observations') or [_table_observation(name, value)]
                    target[subject] = {**previous, 'condition_observations': [
                        *existing, *(cell for cell in incoming_cells if cell not in existing),
                    ]}
                    continue
        if _from_another_table(previous, value):
            name = (previous.get('assay_match') or {}).get('best_requested_assay') or ''
            earlier = list(previous.get('condition_observations') or [_table_observation(name, previous)])
            caption = (value.get('assay_match') or {}).get('visual_table_caption') or ''
            target[subject] = {**previous, 'condition_observations': [
                *earlier, _table_observation(name, value, caption)]}
            continue
        earlier = previous.get('condition_observations') if isinstance(previous, dict) else None
        if not earlier:
            target[subject] = value
            continue
        later = value.get('condition_observations') if isinstance(value, dict) else None
        if not later:
            continue
        observations = list(earlier)
        for cell in later:
            if cell not in observations:
                observations.append(cell)
        target[subject] = {**value, 'condition_observations': observations}
