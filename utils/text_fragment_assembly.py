from __future__ import annotations
import hashlib
import json
from pathlib import Path


def build_text_fragment_assemblies(contexts, candidates, output_dir, audit_path=None, *, relationships=()):
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw
    from PIL import Image, ImageDraw, ImageFont
    from utils.series_member_synthesis import substituent_text_to_attachment_fragment, assemble_member_on_scaffold
    from utils.markush_assembly import _load_mol, _dummy_atoms, _dummy_variable_label, _combine_labeled_substituents
    from utils.markush_text_substituent import normalize_variable_position

    folder = Path(output_dir) / 'text_fragments'; folder.mkdir(parents=True, exist_ok=True)
    assemblies, fragments, gaps = [], [], []
    seen = set()
    scaffolds_by_ref = {
        candidate['ref']: candidate for candidate in candidates
        if candidate.get('ref') and candidate.get('structure_type') == 'markush'
    }
    scaffold_molecules = {
        ref: _load_mol(candidate.get('molblock_full') or candidate.get('molblock') or '')
        for ref, candidate in scaffolds_by_ref.items()
    }
    scaffold_labels = {
        ref: {_dummy_variable_label(molecule.GetAtomWithIdx(site)) for site in _dummy_atoms(molecule)}
        for ref, molecule in scaffold_molecules.items() if molecule is not None
    }
    drawn_rows = {
        (candidate.get('page'), str(review.get('compound_id') or '').strip())
        for candidate in candidates
        if (review := candidate.get('fragment_visual_review'))
        and review.get('visual_role') in {'fragment', 'substituent'}
        and review.get('molnextr_consistent')
        and review.get('has_attachment_evidence')
        and review.get('attachment_site_consistent')
    }
    row_scaffold_refs = {}
    for relationship in relationships:
        ref = relationship.get('scaffold_ref')
        cid = str(relationship.get('compound_id') or '').strip()
        if ref not in scaffolds_by_ref or not cid or cid.lower() == 'none':
            continue
        for page in relationship.get('source_pages') or []:
            row_scaffold_refs.setdefault((page, cid), set()).add(ref)
    for context in contexts or []:
        page = context.get('page')
        local_refs = {ref for ref, candidate in scaffolds_by_ref.items() if candidate.get('page') == page}
        groups = {}
        visual_cells = set()
        for assignment in context.get('text_assignments') or []:
            cid = str(assignment.get('compound_id') or '').strip()
            variable = normalize_variable_position(assignment.get('variable_position') or '')
            text = str(assignment.get('substituent_text') or '').strip()
            if cid and variable and text:
                items = groups.setdefault(cid, {}).setdefault(variable, {})
                if text not in items or assignment.get('source_box'):
                    items[text] = assignment
                if assignment.get('evidence_type') == 'page_image_vision':
                    visual_cells.add((cid, variable, text))
        for cid, assignments in groups.items():
            if (page, cid) in drawn_rows:
                continue
            refs_for_row = row_scaffold_refs.get((page, cid), local_refs)
            matching = [ref for ref in refs_for_row if scaffold_labels.get(ref) == assignments.keys()]
            if len(matching) != 1:
                gaps.append({'page': page, 'compound_id': cid, 'reason': 'No unique scaffold with exactly the assigned sites'})
                continue
            ref = matching[0]
            scaffold = scaffolds_by_ref[ref]
            molecule = scaffold_molecules[ref]
            block = scaffold.get('molblock_full') or scaffold.get('molblock') or ''
            if any(len(texts) != 1 for texts in assignments.values()):
                gaps.append({'page': page, 'compound_id': cid, 'reason': 'Conflicting text for the same row and variable'})
                continue
            members, refs, variables, evidence = [], [], [], []
            for position, (variable, texts) in enumerate(sorted(assignments.items())):
                text, assignment = next(iter(texts.items()))
                fragment = substituent_text_to_attachment_fragment(text, audit_path=audit_path)
                if fragment is None:
                    gaps.append({'page': page, 'compound_id': cid, 'variable': variable, 'reason': 'No unambiguous name-derived attachment fragment'}); break
                AllChem.Compute2DCoords(fragment)
                fragment_smiles = Chem.MolToSmiles(fragment)
                digest = hashlib.sha256(json.dumps([page, cid, variable, text], ensure_ascii=False).encode()).hexdigest()[:20]
                ref = f'text_fragment:{digest}'
                image_path = folder / f'{digest}.png'
                drawing = Draw.MolToImage(fragment, size=(560, 260))
                panel = Image.new('RGB', (560, 340), 'white'); panel.paste(drawing, (0, 70))
                try: font = ImageFont.truetype('DejaVuSans.ttf', 15)
                except OSError: font = ImageFont.load_default()
                ImageDraw.Draw(panel).text((16, 10), f'Compound {cid} | {variable} = {text}', fill='#334155', font=font)
                ImageDraw.Draw(panel).text((16, 38), 'Source: table text; graph: name parser', fill='#64748b', font=font)
                panel.save(image_path)
                fragments.append({'ref': ref, 'page': page, 'structure_type': 'text_substituent',
                    'candidate_source': fragment.GetProp('_LookupSource') if fragment.HasProp('_LookupSource') else 'name_parser',
                    'smiles': fragment_smiles, 'molblock': Chem.MolToMolBlock(fragment), 'molblock_full': Chem.MolToMolBlock(fragment),
                    'image_file': str(image_path), 'segment_file': str(image_path),
                    'source_box': assignment.get('source_box'),
                    'text_evidence': {'compound_id': cid, 'variable': variable, 'substituent_text': text, 'page': page}})
                members.append((variable, fragment)); refs.append(ref); variables.append(variable)
                evidence.append({'compound_id': cid, 'variable': variable, 'mapped_site': variable, 'text': text, 'page': page,
                                 'source': 'page_image_vision' if (cid, variable, text) in visual_cells else 'source_text'})
            else:
                if len(members) == 1:
                    product, reason = assemble_member_on_scaffold(block, Chem.MolToSmiles(members[0][1]), members[0][0])
                else:
                    smiles, molblock, reason, notes = _combine_labeled_substituents(molecule, members)
                    product = Chem.MolFromMolBlock(molblock) if molblock else None
                if product is None or any(atom.GetAtomicNum() == 0 for atom in product.GetAtoms()):
                    gaps.append({'page': page, 'compound_id': cid, 'reason': reason or 'Incomplete assembly'}); continue
                Chem.SanitizeMol(product)
                product = Chem.RemoveHs(product)
                key = (cid, scaffold['ref'], tuple(variables))
                if key in seen:
                    gaps.append({'page': page, 'compound_id': cid, 'reason': 'Duplicate member assignment'}); continue
                seen.add(key)
                assemblies.append({'record_id': f'text_assembly:{cid}:{page}', 'compound_id': cid,
                    'scaffold_ref': scaffold['ref'], 'fragment_refs': refs, 'variable_positions': variables,
                    'source_pages': sorted({scaffold['page'], page}), 'assembly_status': 'assembled', 'blocked_reasons': [],
                    'assembled_smiles': Chem.MolToSmiles(product), 'assembled_molblock': Chem.MolToMolBlock(product),
                    'method': 'name_parser_explicit_attachment', 'normalization_notes': [],
                    'text_assignment_evidence': evidence})
    return assemblies, fragments, gaps


def _heading_name_matches(name, lines):
    compact_name = ''.join(name.split())
    source = ''.join(lines)
    if compact_name in ''.join(source.split()):
        return True
    return compact_name in '-'.join(''.join(line.split()) for line in lines)


def _named_compound_headings(identifiers, pages, audit_path):
    from utils.llm_utils import run_text_json_task
    from utils.model_harness import parse_validated_json_object
    from utils.skill_prompt_loader import render_skill_reference

    task_name = 'extract_named_compound_headings'
    pages = {page['page']: page['markdown'].splitlines() for page in pages if page['markdown'].strip()}
    headings = []
    page_numbers = list(pages)
    for offset in range(0, len(page_numbers), 6):
        batch = {page: pages[page] for page in page_numbers[offset:offset + 6]}

        def parse(response):
            payload = parse_validated_json_object(response, {'required_keys': ['headings']}, task_name)
            if not isinstance(payload['headings'], list):
                raise ValueError('headings must be an array')
            for entry in payload['headings']:
                if not isinstance(entry, dict) or entry.get('compound_id') not in identifiers:
                    raise ValueError('heading identifier was not requested')
                page, first, last = (entry.get(key) for key in ('page', 'first_line', 'last_line'))
                if any(type(value) is not int for value in (page, first, last)):
                    raise ValueError('heading source coordinates must be integers')
                if page not in batch or not 1 <= first <= last <= len(batch[page]):
                    raise ValueError('heading source range is outside the supplied pages')
                lines = batch[page][first - 1:last]
                name = entry.get('name')
                if not isinstance(name, str) or not name.strip() or not _heading_name_matches(name, lines):
                    raise ValueError('heading name does not match the source lines')
                entry['source_quote'] = '\n'.join(lines)
            return payload['headings']

        prompt = render_skill_reference('biocheminsight-text-models',
            'references/extract_named_compound_headings_prompt.md', {
                'IDENTIFIERS': json.dumps(identifiers, ensure_ascii=False),
                'PAGES': '\n\n'.join(
                    f'Page {page}\n' + '\n'.join(f'{index} {line}' for index, line in enumerate(lines, 1))
                    for page, lines in batch.items()
                ),
            })
        headings.extend(run_text_json_task(
            task_name=task_name, prompt=prompt, parser=parse, audit_path=audit_path,
            metadata={'source_pages': list(batch), 'requested_identifiers': identifiers},
        ))
    return headings, page_numbers


def crosscheck_assembly_names(assemblies, contexts, *, audit_path=None):
    from collections import defaultdict
    from rdkit import Chem
    from utils.opsin_local import name_to_smiles

    assemblies = [item for item in assemblies if item.get('assembly_status') == 'assembled' and item.get('compound_id')]
    if not assemblies:
        return
    identifiers = sorted({str(item['compound_id']) for item in assemblies})
    headings = defaultdict(list)
    source_headings, searched_pages = _named_compound_headings(identifiers, contexts, audit_path)
    for heading in source_headings:
        smiles = name_to_smiles(heading['name'])
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        headings[heading['compound_id']].append({
            **heading, 'smiles': Chem.MolToSmiles(molecule, isomericSmiles=True) if molecule else None,
        })

    for assembly in assemblies:
        sources = headings[str(assembly['compound_id'])]
        expected = {source['smiles'] for source in sources if source['smiles']}
        actual = Chem.MolFromSmiles(str(assembly.get('assembled_smiles') or ''))
        actual_smiles = Chem.MolToSmiles(actual, isomericSmiles=True) if actual else None
        status = 'no_named_heading' if not sources and len(searched_pages) == len(contexts) and searched_pages else 'unavailable'
        review = {
            'status': status, 'method': 'source_full_name_local_parse', 'source_headings': sources,
            'searched_pages': searched_pages,
        }
        assembly['independent_name_review'] = review
        if not sources:
            continue
        if len(expected) > 1:
            review['status'] = 'source_conflict'
            continue
        if not expected or not actual_smiles:
            review['status'] = 'unresolved'
            continue
        source = next(item for item in sources if item['smiles'])
        review.update(status='exact_match' if actual_smiles in expected else 'conflict',
                      source_name=source['name'], source_name_smiles=source['smiles'])
        if review['status'] == 'conflict':
            assembly['assembly_status'] = 'blocked'
            assembly['blocked_reasons'] = list(dict.fromkeys([*(assembly.get('blocked_reasons') or []), 'independent_source_name_graph_conflict']))


def crosscheck_assembly_captions(records, page_entities, pdf_file, *, audit_path=None):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import fitz
    from rdkit import Chem
    from utils.llm_utils import run_vision_json_task
    from utils.model_harness import require_json_object
    from utils.opsin_local import name_to_smiles
    from utils.skill_prompt_loader import render_skill_reference

    identifiers = sorted({str(record['COMPOUND_ID']) for record in records})
    matches = {identifier: [] for identifier in identifiers}
    with fitz.open(pdf_file) as document, TemporaryDirectory(prefix='bci-caption-names-') as folder:
        for entity in page_entities:
            captions = {
                item['label_in_page']: item['name'] for item in entity.get('compounds', ())
                if item.get('evidence_kind') == 'drawn_structure' and item.get('label_in_page') and item.get('name')
            }
            if not captions:
                continue
            page_number = entity['page_num']
            image = Path(folder) / f'page-{page_number}.png'
            document[page_number - 1].get_pixmap(dpi=170, alpha=False).save(image)
            task = 'match_compound_captions'
            prompt = render_skill_reference('biocheminsight-vision-models', 'references/match_compound_captions_prompt.md',
                                            {'IDENTIFIERS': json.dumps(identifiers), 'CAPTIONS': json.dumps(captions)})

            def parse(response):
                payload = require_json_object(response, task)
                entries = payload.get('matches')
                if not isinstance(entries, list) or any(
                    not isinstance(item, dict) or item.get('compound_id') not in identifiers
                    or item.get('source_label') not in captions for item in entries
                ):
                    raise ValueError('Caption matches must use the supplied identifiers and labels')
                return entries

            entries = run_vision_json_task(task_name=task, image_file=str(image), prompt=prompt, parser=parse,
                                           audit_path=audit_path, metadata={'page': page_number, 'identifiers': identifiers},
                                           context={'identifiers': identifiers, 'captions': captions})
            for entry in entries:
                label = entry['source_label']
                name = captions[label]
                smiles = name_to_smiles(name)
                molecule = Chem.MolFromSmiles(smiles) if smiles else None
                matches[entry['compound_id']].append({
                    'page': page_number, 'source_label': label, 'name': name,
                    'smiles': Chem.MolToSmiles(molecule) if molecule else None,
                })
    for row in records:
        evidence = matches[str(row['COMPOUND_ID'])]
        if not evidence:
            continue
        expected = {item['smiles'] for item in evidence if item['smiles']}
        molecule = Chem.MolFromSmiles(row['SMILES'])
        review = json.loads(row['INDEPENDENT_NAME_REVIEW'])
        review['source_captions'] = evidence
        if len(expected) > 1:
            review['status'] = 'source_conflict'
        elif expected and molecule:
            review['status'] = 'exact_match' if Chem.MolToSmiles(molecule) in expected else 'conflict'
        if review['status'] == 'exact_match':
            row['LOCAL_EVIDENCE_STATUS'] = 'verified'
            names = {item['name'] for item in evidence if item['smiles'] in expected}
            if len(names) == 1 and not row.get('COMPOUND_NAME'):
                name = names.pop()
                row.update(COMPOUND_NAME=name, SOURCE_NAME_EVIDENCE=name)
        row['INDEPENDENT_NAME_REVIEW'] = json.dumps(review, ensure_ascii=False)


def attach_source_name_candidates(records, page_entities):
    from rdkit import Chem
    from utils.opsin_local import name_to_smiles

    names = {}
    for page in page_entities or ():
        for entity in page.get('compounds', ()):
            if entity.get('evidence_kind') == 'claim_subject':
                continue
            label = str(entity.get('label_in_page') or '').strip()
            name = str(entity.get('name') or '').strip()
            if label and name and entity.get('evidence'):
                names.setdefault(label, set()).add(name)
    for row in records:
        if row.get('STRUCTURE_REVIEW_SOURCE') == 'user' or row.get('NAME_STRUCTURE_CANDIDATE'):
            continue
        candidates = names.get(str(row.get('COMPOUND_ID') or '').strip(), set())
        if len(candidates) != 1:
            continue
        name = next(iter(candidates))
        smiles = name_to_smiles(name)
        if not smiles:
            continue
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or any(atom.GetAtomicNum() == 0 or atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()): continue
        proposal = Chem.MolToSmiles(molecule, isomericSmiles=True)
        current = str(row.get('SMILES') or '')
        if current:
            decoded = Chem.MolFromSmiles(current)
            exact = bool(decoded and Chem.MolToSmiles(decoded, isomericSmiles=True) == proposal)
            row['INDEPENDENT_NAME_REVIEW'] = json.dumps({'status': 'exact_match' if exact else 'conflict', 'source_name': name}, ensure_ascii=False)
            if exact:
                if not row.get('COMPOUND_NAME'):
                    row.update(COMPOUND_NAME=name, SOURCE_NAME_EVIDENCE=name)
                continue
            row['STRUCTURE_RECOVERY_STATUS'] = 'source_name_graph_conflict'
        row.update(COMPOUND_NAME=name, NAME_STRUCTURE_CANDIDATE=proposal,
            NAME_STRUCTURE_SOURCE='source_full_name_local_parse', SOURCE_NAME_EVIDENCE=name)
        if not current: row['STRUCTURE_RECOVERY_STATUS'] = 'name_proposal_requires_review'
