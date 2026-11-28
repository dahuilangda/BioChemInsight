import fitz

from utils.compound_labels import complete_compound_label, resolve_compound_labels
from utils.measurement_evidence import apply_local_evidence


def test_labels_follow_structure_ownership():
    with fitz.open() as document:
        page = document.new_page(width=500, height=500)
        page.insert_text((280, 100), 'Compound 10')
        page.insert_text((280, 220), 'Compound 11')
        page.insert_text((280, 340), 'Compound')
        boxes = [(100, 225, 240, 295), (100, 105, 240, 175), (100, 345, 240, 415)]
        matches = resolve_compound_labels(page, boxes)

    assert {index: match['label'] for index, match in matches.items()} == {
        0: 'Compound 11', 1: 'Compound 10',
    }


def test_equally_close_boxes_leave_label_unresolved():
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((280, 100), 'Compound 10')
        assert resolve_compound_labels(page, [(100, 105, 240, 175)] * 2) == {}


def test_prefix_does_not_replace_document_identity():
    row = {'COMPOUND_ID': 'Compound 10', 'ID_SOURCE': 'document_text'}
    apply_local_evidence(row, {
        'compound_id': 'Compound', 'confidence': 'high', 'gap': '',
        'annotation_text': '', 'observations': [],
    })
    assert row['COMPOUND_ID'] == 'Compound 10'
    assert row['LOCAL_EVIDENCE_STATUS'] == 'needs_review'
    assert not complete_compound_label('Compound No.')
    assert complete_compound_label('Compound 10')


def test_document_labels_api_keeps_box_order():
    from fastapi.testclient import TestClient

    from services.structure_api import app

    with fitz.open() as document:
        page = document.new_page(width=500, height=500)
        page.insert_text((280, 100), 'Compound 10')
        pdf = document.tobytes()

    response = TestClient(app).post(
        '/v1/documents/compound-labels',
        files={'file': ('source.pdf', pdf, 'application/pdf')},
        data={'page': '1', 'boxes': '[[0.2,0.45,0.48,0.59],[0.2,0.21,0.48,0.35]]'},
    )

    assert response.status_code == 200
    first, second = response.json()['labels']
    assert first is None
    assert second['label'] == 'Compound 10'
    assert 0.55 < second['bbox'][0] < 0.57


def test_partial_identity_reaches_visual_fallback(monkeypatch):
    import structure_parser

    row = {'COMPOUND_ID': 'Compound'}
    monkeypatch.setattr(
        structure_parser, 'batch_structure_to_id',
        lambda jobs, batch_size, audit_path: [{'compound_id': 'Compound 10'}],
    )

    resolved = structure_parser._resolve_remaining_ids(
        [{'row': row, 'image_file': 'structure.png'}], 4, None,
    )

    assert resolved == 1
    assert row['COMPOUND_ID'] == 'Compound 10'
