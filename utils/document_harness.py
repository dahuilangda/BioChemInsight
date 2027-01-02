from __future__ import annotations

import copy
import csv
import json
import os
import re
import unicodedata

from utils.model_harness import ModelContractError, ModelEvidenceError
from utils.sequence_evidence import compact_notation, sequence_evidence, sequence_listing_coverage
from utils.review_sources import sequence_notation

SEQUENCE_STRUCTURE_MAX_RESIDUES = 60
SEQUENCE_STRUCTURE_MIN_CYCLIC = 3
CANONICAL_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")


def sequence_structure(sequence: str, cyclic: bool) -> str:
    codes = compact_notation(sequence)
    if not codes or len(codes) > SEQUENCE_STRUCTURE_MAX_RESIDUES:
        return ""
    if not CANONICAL_RESIDUES.issuperset(codes):
        return ""
    if cyclic and len(codes) < SEQUENCE_STRUCTURE_MIN_CYCLIC:
        return ""
    from packages.peptidecore.src.peptidecore import from_helm, from_sequence

    if cyclic:
        helm = f"PEPTIDE1{{{'.'.join(codes)}}}$PEPTIDE1,PEPTIDE1,{len(codes)}:R2-1:R1$$$V2.0"
        return from_helm(helm).smiles
    return from_sequence(codes).smiles


class DocumentHarness:
    def __init__(self, pdf_file: str, output_dir: str = '',
                 structure_pages: list[int] | None = None, *, sequence_pages=(),
                 check_cancel=None, failed_structure_pages=()):
        self.pdf_file = pdf_file
        self.output_dir = output_dir
        self.structure_pages = [int(p) for p in (structure_pages or [])]
        self.sequence_pages = sorted(set(sequence_pages))
        self.failed_structure_pages = sorted(set(failed_structure_pages))
        self.page_reads_failed = []
        self.check_cancel = check_cancel
        self.page_entities: list[dict] = []
        self.sequence_entries: list[dict] = []
        self._links: list[dict] = []
        self._corrections: list[dict] = []
        self._seq_entity_ids: dict[tuple, str] = {}
        self._sequences_filed = False
        from services.document_ledger import DocumentLedger
        doc_id = os.path.splitext(os.path.basename(pdf_file or ''))[0] or 'document'
        self._ledger = DocumentLedger(doc_id)

    def ensure_sequences(self, page_callback=None) -> list:
        self.ensure_page_entities(page_callback)
        all_seqs = []
        for records in self.by_id().values():
            all_seqs.extend(records)
        return all_seqs

    def by_id(self) -> dict[str, list]:
        index: dict[str, list] = {}
        from utils.sequence_parser import SequenceRecord
        from utils.page_extractor import one_letter_sequence
        for record in self.page_entities:
            page = record.get('page_num')
            for seq in record.get('sequences', []) or []:
                if not isinstance(seq, dict) or not isinstance(seq.get('seq_id'), str):
                    raise ModelContractError(f'Page {page} sequence requires a string seq_id')
                if type(seq.get('cyclic')) is not bool:
                    raise ModelContractError(f'Page {page} sequence cyclic must be a boolean')
                if seq.get("notation_unverified"):
                    continue
                seq_id = seq['seq_id'].strip().casefold()
                seq['sequence_one_letter'] = sequence = one_letter_sequence(
                    seq.get('sequence_one_letter'), f'Page {page} sequence_one_letter')
                notation = str(seq.get('sequence_text') or '').strip()
                if not seq_id or not (sequence or notation):
                    continue
                index.setdefault(seq_id, []).append(SequenceRecord(
                    sequence=sequence, kind='aa', seq_id=seq_id,
                    page_num=page, cyclic=seq['cyclic'],
                    confidence=0.9, source_span=notation))
        if self._ledger is not None and not self._sequences_filed:
            self._file_sequences_in_ledger(index)
        return index

    def _file_sequences_in_ledger(self, index: dict[str, list]) -> None:
        from services.document_ledger import SequenceEntity
        for key in sorted(index):
            for i, record in enumerate(index[key]):
                entity_id = f"seq_p{record.page_num}_{key or 'x'}_{i}"
                self._ledger.add_sequence(SequenceEntity(
                    entity_id=entity_id, page=int(record.page_num or 0),
                    codes=list(record.sequence), seq_id=key,
                    source='vlm_page_read'))
                self._seq_entity_ids[
                    (record.page_num, key, record.sequence)] = entity_id
        self._sequences_filed = True

    def ensure_page_entities(self, page_callback=None) -> list[dict]:
        expected = set(self.structure_pages) | set(self.sequence_pages)
        if not expected:
            return []
        if not self.page_entities:
            from utils.page_extractor import PageEntityExtractor
            audit_path = os.path.join(self.output_dir, 'model_calls.jsonl') if self.output_dir else None
            extractor = PageEntityExtractor(audit_path=audit_path, check_cancel=self.check_cancel)
            records = extractor.extract_pages(self.pdf_file, sorted(expected), page_callback)
            failed = list(extractor.failed_pages)
        else:
            records = self.page_entities
            read = {record.get('page_num') for record in records
                    if isinstance(record, dict) and record.get('ok') is True}
            failed = [item for item in self.page_reads_failed if item['page'] not in read]
        if not isinstance(records, list):
            raise ModelContractError('Page evidence must be a list')
        seen = set()
        for record in records:
            if not isinstance(record, dict):
                raise ModelContractError('Page evidence record must be an object')
            page = record.get('page_num')
            if type(page) is not int or page not in expected or page in seen:
                raise ModelContractError(f'Unexpected or duplicate page evidence: {page!r}')
            seen.add(page)
            if record.get('ok') is not True:
                failed.append({'page': page, 'error': str(record.get("error", "unverified record"))})
                continue
            for key in ('compounds', 'sequences', 'sequence_entries', 'rgroup_definitions'):
                if not isinstance(record.get(key), list):
                    raise ModelContractError(f'Page {page} evidence requires {key} list')
            if not isinstance(record.get('page_summary'), str):
                raise ModelContractError(f'Page {page} evidence requires page_summary string')
        missing = expected - seen - {item['page'] for item in failed}
        if missing:
            raise ModelEvidenceError(f'Missing page evidence: {sorted(missing)}')
        kept = sorted(
            (record for record in records if record.get('ok') is True),
            key=lambda record: record['page_num'])
        if kept != self.page_entities:
            self.page_entities = kept
        self.page_reads_failed = failed
        return self.page_entities

    def preview_sequence_rows(self, records: list[dict], structure_rows: list[dict]) -> list[dict]:
        preview = copy.copy(self)
        preview.page_entities = [record for record in records if isinstance(record, dict) and record.get('ok') is True]
        return preview.sequence_rows(structure_rows)

    def sequence_rows(self, structure_rows: list[dict]) -> list[dict]:
        linked = {
            (str(row.get("SEQUENCE_REF") or "").strip().casefold(), compact_notation(row.get("SEQUENCE_TEXT")))
            for row in structure_rows
        }
        linked_labels = {
            (str(row.get("COMPOUND_ID") or "").strip(), compact_notation(row.get("SEQUENCE_TEXT")))
            for row in structure_rows if not row.get("SEQUENCE_REF") and row.get("COMPOUND_ID")
        }
        rows = []
        by_sequence = {}
        by_label = {}
        evidence = sequence_evidence(self.page_entities)
        readings = {}
        transcriptions = {}
        for entry in evidence:
            ref = entry["seq_id"].strip().casefold()
            reader = ("seq_id", ref) if ref else ("source_label", entry.get("source_label", "").strip())
            if not reader[1]:
                continue
            reading = (compact_notation(sequence_notation(entry["sequence_one_letter"], entry["sequence_text"])),
                       bool(entry.get("cyclic")))
            transcriptions.setdefault(reader, set()).add(reading)
            if not entry.get("notation_unverified"):
                readings.setdefault(reader, set()).add(reading)
        for row in structure_rows:
            if row.get("STRUCTURE_TYPE") != "sequence_only" or row.get("STRUCTURE_REVIEW_SOURCE") == "user":
                continue
            ref = str(row.get("SEQUENCE_REF") or "").strip().casefold()
            label = str(row.get("COMPOUND_ID") or "").strip()
            notation = str(row.get("SEQUENCE_TEXT") or "").strip()
            if notation and (ref or label):
                key = ("seq_id", ref, compact_notation(notation)) if ref else ("source_label", label, compact_notation(notation))
                cyclic = str(row.get("SEQUENCE_CYCLIC", False)).lower() == "true"
                by_sequence.setdefault((*key, cyclic, str(row.get("CHAIN_ROLE") or "").strip()), row)
        for entry in sorted(evidence, key=lambda entry: bool(entry.get("notation_unverified"))):
            ref = entry["seq_id"].strip()
            label = entry.get("source_label", "").strip()
            notation = sequence_notation(entry["sequence_one_letter"], entry["sequence_text"])
            if not notation:
                continue
            key = ("seq_id", ref.casefold(), compact_notation(notation)) if ref else (
                "source_label", label, compact_notation(notation))
            key = (*key, bool(entry.get("cyclic")), entry.get("chain_role", "").strip())
            identified = bool(ref or label)
            pages = set(entry["source_pages"]) | set(entry["annotation_pages"])
            regions = entry.get("source_regions") or {}
            if identified and key in by_sequence:
                row = by_sequence[key]
                existing = row.get("source_pages") or []
                if isinstance(existing, str):
                    try:
                        existing = json.loads(existing)
                    except ValueError:
                        existing = []
                previous = {int(value) for value in existing if str(value).isdecimal()} if isinstance(existing, list) else set()
                if str(row.get("PAGE_NUM")).isdecimal():
                    previous.add(int(row["PAGE_NUM"]))
                row["source_pages"] = json.dumps(sorted(previous | pages))
                if regions:
                    row["SEQUENCE_REGIONS"] = json.dumps({**regions, **json.loads(row.get("SEQUENCE_REGIONS") or "{}")})
                if entry.get("status") == "complete" and row.get("SEQUENCE_STATUS") != "source_conflict":
                    row["SEQUENCE_STATUS"] = "complete"
                for field, evidence in (("COMPOUND_ID", "source_label"), ("CHAIN_ROLE", "chain_role")):
                    if not row.get(field):
                        row[field] = entry.get(evidence, "").strip()
                continue
            if (ref and (ref.casefold(), compact_notation(notation)) in linked) or (
                not ref and (label, compact_notation(notation)) in linked_labels
            ):
                continue
            reader = ("seq_id", ref.casefold()) if ref else ("source_label", label)
            agreed = (not reader[1] or len(readings.get(reader, ())) == 1
                      or not readings.get(reader) and len(transcriptions.get(reader, ())) <= 1)
            structure = (
                sequence_structure(entry["sequence_one_letter"], bool(entry.get("cyclic")))
                if agreed and not entry.get("notation_unverified") and entry.get("status") != "incomplete" else ""
            )
            row = {
                "COMPOUND_ID": label,
                "PAGE_NUM": entry["page"],
                "STRUCTURE_TYPE": "sequence_only",
                "SMILES": "",
                "SEQUENCE_SMILES": structure,
                "SEQUENCE_REF": ref,
                "SEQUENCE_TEXT": notation,
                "SEQUENCE_REGIONS": json.dumps(regions),
                "SEQUENCE_CYCLIC": bool(entry.get("cyclic")),
                "CHAIN_ROLE": entry.get("chain_role", "").strip(),
                "SEQUENCE_STATUS": entry.get("status", "") if agreed else "source_conflict",
                "source_pages": json.dumps(sorted(pages)),
            }
            rows.append(row)
            if identified:
                by_sequence[key] = row
            if label and entry.get("cyclic") and entry["sequence_text"] and not entry.get("notation_unverified"):
                by_label.setdefault(label, []).append(row)
        for variants in by_label.values():
            notations = {
                compact_notation(row["SEQUENCE_TEXT"][2:-1]
                                 if row["SEQUENCE_TEXT"].startswith("c(") and row["SEQUENCE_TEXT"].endswith(")")
                                 else row["SEQUENCE_TEXT"])
                for row in variants
            }
            if len(notations) > 1:
                for row in variants:
                    row["SEQUENCE_STATUS"] = "source_conflict"
                    row["SEQUENCE_SMILES"] = ""
        return rows

    def attach_sequence_evidence(self, rows: list[dict]) -> None:
        by_id = {}
        by_label = {}
        annotated_refs = {}
        notation_refs = {}
        for page in self.page_entities:
            for annotation in page.get("sequence_annotations", ()):
                label = annotation["source_label"].strip().casefold()
                ref = annotation["seq_id"].strip().casefold()
                if label and ref:
                    annotated_refs.setdefault(label, set()).add(ref)
            for entry in page.get("sequence_entries", ()):
                notation = unicodedata.normalize("NFKC", entry.get("sequence_text", "")).strip()
                ref = entry.get("seq_id", "").strip().casefold()
                if notation and ref:
                    notation_refs.setdefault(compact_notation(notation), {}).setdefault(ref, set()).add(page["page_num"])
        for entry in sequence_evidence(self.page_entities):
            if entry.get("status") == "incomplete":
                continue
            if ref := entry["seq_id"].strip().casefold():
                by_id.setdefault(ref, []).append(entry)
            for label in {value.casefold() for value in entry["source_labels"]}:
                by_label.setdefault(label, []).append(entry)
        for row in rows:
            ref = str(row.get("SEQUENCE_REF") or "").strip().casefold()
            label = str(row.get("COMPOUND_ID") or "").strip().casefold()
            declared_refs = annotated_refs.get(label, set())
            notation_pages = {}
            if not declared_refs and ref not in by_id:
                notation = unicodedata.normalize("NFKC", str(row.get("SEQUENCE_TEXT") or row.get("PEPTIDE_NOTATION") or "")).strip()
                notation_pages = notation_refs.get(compact_notation(notation), {})
                declared_refs = set(notation_pages)
            if len(declared_refs) == 1 and (not ref or ref not in by_id or row.get("STRUCTURE_TYPE") == "sequence_only"):
                declared_ref = next(iter(declared_refs))
                if declared_ref in by_id:
                    ref = declared_ref
                    row["SEQUENCE_REF"] = by_id[ref][0]["seq_id"].strip()
            matches = by_id.get(ref, []) if ref else by_label.get(label, [])
            if ref in declared_refs:
                listing = [entry for entry in matches if entry.get("in_sequence_listing")]
                if listing:
                    matches = listing
            row_page = str(row.get("PAGE_NUM") or "")
            local = [entry for entry in matches if any(str(page) == row_page for page in entry["source_pages"])]
            if local:
                matches = local
            variants = {
                (entry["seq_id"].strip().casefold(),
                 compact_notation(sequence_notation(entry["sequence_one_letter"], entry["sequence_text"])))
                for entry in matches
            }
            if len(variants) != 1:
                refs = {seq_id for seq_id, _ in variants}
                if len(refs) == 1 and not row.get("SEQUENCE_REF"):
                    row["SEQUENCE_REF"] = matches[0]["seq_id"].strip()
                    row["SEQUENCE_STATUS"] = "source_conflict"
                continue
            entry = matches[0]
            if not row.get("SEQUENCE_REF") and entry["seq_id"].strip():
                row["SEQUENCE_REF"] = entry["seq_id"].strip()
            if not (row.get("SEQUENCE_TEXT") or row.get("PEPTIDE_NOTATION")):
                row["SEQUENCE_TEXT"] = sequence_notation(entry["sequence_one_letter"], entry["sequence_text"])
            local_notation = row.get("SEQUENCE_TEXT") or row.get("PEPTIDE_NOTATION")
            notation_source_pages = {
                page for entry in by_label.get(label, ())
                for page in entry["source_pages"]
                if str(page) == row_page or compact_notation(
                    sequence_notation(entry["sequence_one_letter"], entry["sequence_text"])
                ) == compact_notation(local_notation)
            }
            row["SEQUENCE_EVIDENCE_PAGES"] = json.dumps(sorted({
                page for match in matches for page in (*match["source_pages"], *match["annotation_pages"])
            } | notation_pages.get(ref, set()) | notation_source_pages))

    def _link_sequence_entries(self, rows: list[dict]) -> list[dict]:
        entries_by_id: dict[str, list[dict]] = {}
        for entity in self.page_entities:
            for entry in entity.get('sequence_entries', []):
                seq_id = str(entry.get('seq_id') or '').strip().casefold()
                if seq_id and str(entry.get('sequence_text') or '').strip():
                    entries_by_id.setdefault(seq_id, []).append(entry)
        for row in rows:
            ref = str(row.get('SEQUENCE_REF') or '').strip().casefold()
            entries = entries_by_id.get(ref, [])
            readings = [entry['sequence_text'].strip() for entry in entries]
            if len({compact_notation(value) for value in readings}) != 1:
                continue
            notation = sequence_notation("", readings[0])
            if notation and not row.get("SEQUENCE_TEXT"):
                row["SEQUENCE_TEXT"] = notation
            for field in ('molecular_weight', 'molecular_formula', 'exact_mass',
                          'purity_percent', 'observed_ion'):
                values = {entry[field] for entry in entries
                          if entry.get(field) not in (None, '')}
                if len(values) == 1:
                    row[field.upper()] = next(iter(values))
        return rows

    def _label_index(self) -> dict[str, dict]:
        index: dict[str, dict] = {}
        for record in self.page_entities:
            page = record.get('page_num')
            for compound in record.get('compounds', []) or []:
                if compound.get('evidence_kind') in {'claim_subject', 'definition'}:
                    continue
                label = str(compound.get('label_in_page') or '').strip()
                if not label:
                    continue
                for key in (label.casefold(), f"p{page}:{label.casefold()}"):
                    index.setdefault(key, compound)
        return index

    def _file_row_figure(self, row: dict, index: int, page) -> object | None:
        if self._ledger is None:
            return None
        from services.document_ledger import EvidenceRecord, FigureEntity
        compound_id = str(row.get('COMPOUND_ID') or '').strip()
        smiles = str(row.get('SMILES') or '').strip()
        entity_id = f"fig_p{page}_{compound_id or 'row'}_{index}"
        figure = FigureEntity(
            entity_id=entity_id, page=int(page) if page else 0, bbox=[],
            smiles=smiles or None, compound_id=compound_id or None,
            compound_name=str(row.get('COMPOUND_NAME') or '').strip() or None)
        if smiles:
            figure.evidence.append(EvidenceRecord(
                skill='structure_decode', input_ref=f"page:{page}",
                output_digest=smiles[:80],
                confidence=0.9, detail='structures.csv decode'))
        self._ledger.add_figure(figure)
        return figure

    def reconcile_structures(self, rows: list[dict]) -> list[dict]:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import AllChem
        RDLogger.DisableLog("rdApp.*")

        seq_ids = self.by_id()
        labels = self._label_index()
        rows = self._link_sequence_entries(rows)
        self.attach_sequence_evidence(rows)
        for row_index, row in enumerate(rows):
            if not str(row.get('COMPOUND_NAME') or '').strip():
                page = row.get('PAGE_NUM')
                for probe in (str(row.get('COMPOUND_ID') or '').strip().casefold(),
                              f"p{page}:{str(row.get('COMPOUND_ID') or '').strip().lower()}"):
                    entity = labels.get(probe)
                    if entity and str(entity.get('name') or '').strip():
                        row['COMPOUND_NAME'] = entity['name']
                        break
            ref = str(row.get('SEQUENCE_REF') or '').strip().casefold()
            compound_id = str(row.get('COMPOUND_ID') or '').strip()
            figure = self._file_row_figure(row, row_index, row.get('PAGE_NUM'))
            if not ref:
                if figure is not None:
                    figure.smiles_valid = bool(figure.smiles)
                continue
            page_records = seq_ids.get(ref, [])
            page = row.get('PAGE_NUM')
            variants = {
                (record.sequence, compact_notation(record.source_span), record.cyclic)
                for record in page_records
            }
            link = {
                'compound_id': compound_id or f'SEQ{ref}',
                'sequence_ref': ref,
                'page_num': page,
                'sequences_found': [r.asdict() for r in page_records],
            }
            self._links.append(link)
            if figure is not None:
                figure.seq_id = ref
                from services.document_ledger import EvidenceRecord
                figure.evidence.append(EvidenceRecord(
                    skill='vlm_page_read', input_ref=f"page:{page}:seq:{ref}",
                    output_digest=(page_records[0].source_span or page_records[0].sequence)[:80] if len(variants) == 1 else '',
                    confidence=0.9 if len(variants) == 1 else 0.3,
                    detail='page-read sequence record'))
            if not page_records:
                self._corrections.append({
                    'compound_id': compound_id, 'sequence_ref': ref,
                    'action': 'no_sequence_record_on_page', 'page_num': page})
                if figure is not None:
                    from services.document_ledger import Gap
                    self._ledger.add_gap(Gap(
                        entity_id=figure.entity_id, field='sequence_ref',
                        reason_code='no_sequence_record_on_page',
                        attempted=['vlm_page_read']))
                continue
            if len(variants) > 1:
                self._corrections.append({
                    'compound_id': compound_id, 'sequence_ref': ref,
                    'action': 'conflicting_sequence_records', 'page_num': page})
                if figure is not None:
                    from services.document_ledger import Gap, Resolution
                    self._ledger.add_gap(Gap(
                        entity_id=figure.entity_id, field='sequence_ref',
                        reason_code='conflicting_sequence_records',
                        attempted=['vlm_page_read']))
                    figure.resolution = Resolution.REVIEW_QUEUED
                continue
            record = page_records[0]
            if not (row.get('SEQUENCE_TEXT') or row.get('PEPTIDE_NOTATION')):
                row['SEQUENCE_TEXT'] = sequence_notation(record.sequence, record.source_span)
            if figure is not None:
                figure.seq_residues = list(record.sequence)
            smiles = str(row.get('SMILES') or '').strip()
            if not smiles:
                if figure is not None:
                    from services.document_ledger import Gap, Resolution
                    self._ledger.add_gap(Gap(entity_id=figure.entity_id, field='smiles',
                        reason_code='typed_peptide_evidence_required', attempted=['structure_decode']))
                    figure.resolution = Resolution.REVIEW_QUEUED
                continue
            derived = sequence_structure(record.sequence, cyclic=record.cyclic) if record.sequence else None
            pm, gm = Chem.MolFromSmiles(smiles), Chem.MolFromSmiles(derived) if derived else None
            if figure is not None:
                figure.smiles_valid = pm is not None
            if pm is not None and gm is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(pm, 2, 1024)
                fg = AllChem.GetMorganFingerprintAsBitVect(gm, 2, 1024)
                similarity = DataStructs.TanimotoSimilarity(fp, fg)
                link['tanimoto_vs_sequence'] = round(similarity, 3)
                same_graph = Chem.MolToSmiles(pm, isomericSmiles=True) == Chem.MolToSmiles(gm, isomericSmiles=True)
                link['exact_graph_agreement'] = same_graph
                if not same_graph:
                    row['SEQUENCE_STRUCTURE_MISMATCH'] = round(similarity, 3)
                    self._corrections.append({
                        'compound_id': compound_id, 'sequence_ref': ref,
                        'action': 'mismatch_flagged', 'tanimoto': round(similarity, 3)})
                    if figure is not None:
                        from services.document_ledger import (Contradiction,
                                                              Resolution)
                        self._ledger.add_contradiction(Contradiction(
                            kind='seq-mismatch', entity_id=figure.entity_id,
                            source_a='structure_decode',
                            source_b=f"sequence:{ref}",
                            detail_a=f"decode vs sequence tanimoto={round(similarity, 3)}",
                            detail_b=f"seq {record.sequence[:80]}"))
                        figure.resolution = Resolution.REVIEW_QUEUED
                        figure.reason_code = 'SEQUENCE_MISMATCH'
                else:
                    self._corrections.append({
                        'compound_id': compound_id, 'sequence_ref': ref,
                        'action': 'exact_base_graph_agreement', 'tanimoto': round(similarity, 3)})
                    if figure is not None:
                        from services.document_ledger import Resolution
                        figure.resolution = Resolution.RESOLVED
        return rows

    def coverage_report(self, rows: list[dict]) -> dict:
        from rdkit import Chem

        pages = {}
        invalid_smiles = []
        rows_with_smiles = 0
        for page in sorted(set(self.structure_pages) | set(self.sequence_pages)):
            pages[page] = {'structures_total': 0, 'structures_with_smiles': 0,
                           'structures_with_invalid_smiles': 0, 'filtered': 0, 'sequences': 0}
        for row in rows:
            page = row.get('PAGE_NUM')
            bucket = pages.get(page)
            if row.get('FILTERED_OUT'):
                if bucket is not None:
                    bucket['filtered'] += 1
                continue
            if bucket is not None:
                bucket['structures_total'] += 1
            smiles = str(row.get('SMILES') or '').strip()
            if not smiles:
                continue
            rows_with_smiles += 1
            if bucket is not None:
                bucket['structures_with_smiles'] += 1
            if Chem.MolFromSmiles(smiles) is None:
                invalid_smiles.append({
                    'page': page,
                    'compound_id': row.get('COMPOUND_ID'),
                    'structure_type': row.get('STRUCTURE_TYPE'),
                })
                if bucket is not None:
                    bucket['structures_with_invalid_smiles'] += 1
        page_seqs = self.by_id()
        for ref, records in page_seqs.items():
            for record in records:
                bucket = pages.get(record.page_num)
                if bucket is not None:
                    bucket['sequences'] += 1
        return {
            'pdf': os.path.abspath(self.pdf_file),
            'failed_structure_pages': self.failed_structure_pages,
            'page_reads_failed': self.page_reads_failed,
            'sequence_pages': self.sequence_pages,
            'pages': {str(k): v for k, v in sorted(pages.items())},
            'total_rows': len(rows),
            'rows_with_smiles': rows_with_smiles,
            'rows_with_valid_smiles': rows_with_smiles - len(invalid_smiles),
            'invalid_smiles': invalid_smiles,
            'sequence_records': sum(len(v) for v in page_seqs.values()),
            'sequence_table_entries': sum(len(e.get('sequence_entries', [])) for e in self.page_entities),
            'links': self._links,
            'corrections': self._corrections,
        }

    def service_report(self) -> dict:
        report = {}
        try:
            import constants
            import requests
            url = getattr(constants, 'LLM_OPENAI_COMPATIBLE_MODEL_URL', '')
            if url:
                resp = requests.get(url.rstrip('/') + '/models', timeout=5,
                                    headers={'Authorization': 'Bearer ' + str(
                                        getattr(constants, 'LLM_OPENAI_COMPATIBLE_MODEL_KEY', ''))})
                models = [m.get('id') for m in resp.json().get('data', [])][:5]
                report['llm_endpoint'] = {'url': url, 'models': models, 'ok': resp.ok}
        except Exception as exc:
            report['llm_endpoint'] = {'ok': False,
                                      'error': f"{type(exc).__name__}: {str(exc)[:80]}"}
        return report

    def write_outputs(self, rows: list[dict]) -> dict:
        if not self.output_dir:
            return {}
        os.makedirs(self.output_dir, exist_ok=True)
        paths = {}
        sequences = sequence_evidence(self.page_entities)
        if sequences:
            seq_path = os.path.join(self.output_dir, 'sequences.csv')
            with open(seq_path, 'w', encoding='utf-8', newline='') as fh:
                writer = csv.writer(fh)
                writer.writerow(('SEQ_ID', 'PAGE_NUM', 'KIND', 'CYCLIC', 'CONFIDENCE', 'SEQUENCE',
                                 'SOURCE_NOTATION', 'SOURCE_PAGES', 'SUBJECT', 'CHAIN_ROLE', 'STATUS',
                                 'ANNOTATION_PAGES', 'SEQUENCE_REGIONS'))
                for record in sequences:
                    writer.writerow((record['seq_id'], record['page'], 'aa', record['cyclic'], '',
                                     record['sequence_one_letter'], record['sequence_text'], json.dumps(record['source_pages']),
                                     record.get('source_label', ''), record.get('chain_role', ''),
                                     record.get('status', ''), json.dumps(record['annotation_pages']),
                                     json.dumps(record.get('source_regions') or {})))
            paths['sequences'] = seq_path
        report = self.coverage_report(rows)
        report['sequence_listing'] = sequence_listing_coverage(self.page_entities)
        report['sequence_records_complete'] = sum(record.get('status') == 'complete' for record in sequences)
        report['sequence_records_incomplete'] = sum(record.get('status') == 'incomplete' for record in sequences)
        report['sequence_tables_without_rows'] = sum(bool(page.get('sequence_table_empty')) for page in self.page_entities)
        report['sequence_tables_unread'] = [
            {'page': page['page_num'], 'error': page['sequence_table_error']}
            for page in self.page_entities if page.get('sequence_table_error')]
        report['services'] = self.service_report()
        report['page_entities'] = self.page_entities
        report_path = os.path.join(self.output_dir, 'coverage_report.json')
        with open(report_path, 'w', encoding='utf-8') as fh:
            json.dump(report, fh, ensure_ascii=False, indent=1, default=str)
        paths['coverage'] = report_path
        ledger_path = os.path.join(self.output_dir, 'document_ledger.json')
        self._ledger.save(ledger_path)
        paths['ledger'] = ledger_path
        return paths
