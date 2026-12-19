from pathlib import Path
import json
import os
import uuid


def source_region_bounds(row):
    try:
        evidence = json.loads(Path(row['BOX_COORDS_FILE']).read_text())
        x0, y0, x1, y1 = evidence['box']
        width, height = evidence['page_width'], evidence['page_height']
        return x0 / width, y0 / height, x1 / width, y1 / height
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return None


def source_region_overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def render_source_region(pdf_file, row, target):
    import fitz

    bounds = source_region_bounds(row)
    if not bounds:
        return None
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        return None
    with fitz.open(pdf_file) as document:
        page = document[int(row['PAGE_NUM']) - 1]
        rect = page.rect
        clip = fitz.Rect(rect.x0 + x0 * rect.width, rect.y0 + y0 * rect.height,
                         rect.x0 + x1 * rect.width, rect.y0 + y1 * rect.height)
        target.parent.mkdir(parents=True, exist_ok=True)
        page.get_pixmap(dpi=300, clip=clip, alpha=False).save(target)
    return target


def review_template_scope(pdf_file, page_number, rows, *, audit_path=None):
    from tempfile import TemporaryDirectory

    import fitz
    from PIL import Image, ImageDraw
    from utils.llm_utils import run_vision_json_task
    from utils.model_harness import require_json_object
    from utils.skill_prompt_loader import render_skill_reference

    templates = {
        str(index): {'source_label': row.get('COMPOUND_ID') or '', 'box': [round(point * 1000) for point in bounds]}
        for index, row in enumerate(rows) if (bounds := source_region_bounds(row))
    }
    if not templates:
        return 0
    task = 'review_template_scope'

    def parse(response):
        entries = require_json_object(response, task).get('templates')
        if not isinstance(entries, list) or len(entries) != len(templates):
            raise ValueError('A scope decision is required for every template')
        reviewed = {}
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError('A template decision must be an object')
            ref = entry.get('ref')
            scope = entry.get('scope')
            members = entry.get('member_ids')
            evidence = entry.get('evidence')
            if (
                ref not in templates or ref in reviewed or scope not in {'open_scope', 'enumerated_members', 'unresolved'}
                or not isinstance(members, list) or any(not isinstance(member, str) or not member.strip() for member in members)
                or bool(members) != (scope == 'enumerated_members')
                or not isinstance(evidence, str) or not evidence.strip()
            ):
                raise ValueError('Invalid template scope evidence')
            reviewed[ref] = entry
        return reviewed

    with fitz.open(pdf_file) as document, TemporaryDirectory(prefix='bci-template-scope-') as folder:
        image = Path(folder) / 'source.png'
        document[page_number - 1].get_pixmap(dpi=170, alpha=False).save(image)
        with Image.open(image) as source:
            marked = source.convert('RGB')
        draw = ImageDraw.Draw(marked)
        for ref, template in templates.items():
            box = [round(point * size / 1000) for point, size in zip(template['box'], marked.size * 2)]
            draw.rectangle(box, outline='#d33b32', width=4)
            draw.text((box[0], box[1] - 12), ref, fill='#d33b32')
        marked.save(image)
        prompt = render_skill_reference(
            'biocheminsight-vision-models', 'references/review_template_scope_prompt.md',
            {'TEMPLATES': json.dumps(templates, ensure_ascii=False)},
        )
        reviewed = run_vision_json_task(
            task_name=task, image_file=str(image), prompt=prompt, parser=parse,
            audit_path=audit_path, metadata={'page': page_number}, context={'templates': templates},
        )
    for ref, evidence in reviewed.items():
        rows[int(ref)]['MARKUSH_SCOPE_EVIDENCE'] = json.dumps({**evidence, 'page': page_number}, ensure_ascii=False)
    return len(reviewed)


def _inventory_boxes(page_image, subjects, width, height, audit_path):
    from utils.llm_utils import run_vision_json_task
    from utils.model_harness import ModelContractError, require_json_object
    from utils.skill_prompt_loader import render_skill_reference

    task = "locate_inventory_structures"
    prompt = render_skill_reference(
        "biocheminsight-vision-models", "references/locate_inventory_structures_prompt.md",
        {"SUBJECTS": json.dumps(subjects, ensure_ascii=False)},
    )

    def parse(response):
        payload = require_json_object(response, task)
        regions = payload.get("regions")
        if not isinstance(regions, list):
            raise ModelContractError("regions must be a list")
        seen = set()
        detected = []
        for region in regions:
            if not isinstance(region, dict):
                raise ModelContractError("Each region must be an object")
            subject, box = region.get("subject"), region.get("box")
            if subject not in subjects or subject in seen or not isinstance(box, list):
                raise ModelContractError("Each requested subject must have exactly one region")
            seen.add(subject)
            if not box:
                continue
            if len(box) != 4 or any(type(value) is not int or not 0 <= value <= 1000 for value in box):
                raise ModelContractError(f"Invalid region for {subject}")
            x0, y0, x1, y1 = box
            if not x0 < x1 or not y0 < y1:
                raise ModelContractError(f"Invalid box ordering for {subject}")
            detected.append({"subject": subject, "bbox": [
                round(x0 * width / 1000), round(y0 * height / 1000),
                round(x1 * width / 1000), round(y1 * height / 1000),
            ]})
        if seen != set(subjects):
            raise ModelContractError("Return a region decision for every requested subject")
        return detected

    return run_vision_json_task(
        task_name=task, image_file=str(page_image), prompt=prompt, parser=parse,
        audit_path=audit_path, context={"subjects": subjects},
    )


def locate_structure_regions(
    pdf_file, page_number, output_dir, records, confidence=.15, *, subjects=(), audit_path=None,
):
    import fitz
    from utils.api_harness import APIHarness
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf_file) as document:
        page = document[page_number - 1]
        bounds = page.rect
        pixmap = page.get_pixmap(dpi=180, alpha=False)
        if page_number > 1:
            document[page_number - 2].get_pixmap(dpi=180, alpha=False).save(folder / f'page_{page_number - 1}.png')
    page_image = folder / f'page_{page_number}.png'; pixmap.save(page_image)
    if subjects:
        detected = _inventory_boxes(page_image, subjects, pixmap.width, pixmap.height, audit_path)
    else:
        client = APIHarness(os.environ.get('STRUCTURE_API_BASE_URL', 'http://harness-api:8011'), timeout=120)
        client.session.trust_env = False
        detected = client.image('detect', page_image, {}, {'conf': confidence}).get('structures', [])
    known = []
    for row in records:
        if str(row.get('PAGE_NUM') or row.get('page_num') or row.get('page')) != str(page_number): continue
        if region := source_region_bounds(row):
            known.append(region)
    additions = []
    for item in detected:
        box = item.get('bbox')
        if not isinstance(box, list) or len(box) != 4: continue
        x0,y0,x1,y1 = box
        if not 0 <= x0 < x1 <= pixmap.width or not 0 <= y0 < y1 <= pixmap.height: continue
        normalized = [x0/pixmap.width,y0/pixmap.height,x1/pixmap.width,y1/pixmap.height]
        subject = item.get('subject')
        if any(source_region_overlap(normalized, previous) >= .6 for previous in known):
            continue
        known.append(normalized)
        region_id = uuid.uuid4().hex
        crop = folder / f'{region_id}.png'
        from PIL import Image
        with Image.open(page_image) as image: image.crop((x0,y0,x1,y1)).save(crop)
        box_path = folder / f'{region_id}.json'
        evidence_box = [normalized[0]*bounds.width,normalized[1]*bounds.height,normalized[2]*bounds.width,normalized[3]*bounds.height]
        box_path.write_text(json.dumps({'box': evidence_box,'page_width':bounds.width,'page_height':bounds.height,'source':'inventory_review' if subject else 'detector_recovery'}))
        additions.append({'RECORD_ID':region_id,'COMPOUND_ID':'','SMILES':'','PAGE_NUM':page_number,
            'SEGMENT_FILE':str(crop),'PAGE_IMAGE_FILE':str(page_image),'BOX_COORDS_FILE':str(box_path),
            'SOURCE':'inventory_review' if subject else 'detector_recovery',
            'EXPECTED_COMPOUND_ID':subject or '', 'STRUCTURE_RECOVERY_STATUS':'geometry_only',
            'DETECTION_CONFIDENCE':str(item.get('score') or '')})
    return additions
