from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

TASK = 'describe_assays'
CONTEXT_FILE = 'assay_context.json'
PAGE_TEXT_FILE = 'assay_page_contents.json'
PASSAGE_CHARS = 4500
LEGEND_CHARS = 1800
MAX_METHOD_PASSAGES = 4
MAX_LEGEND_PASSAGES = 3
TERMS = re.compile(r'[A-Za-z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)*')
GENERIC_TERMS = frozenset({
    'ic50', 'ec50', 'ed50', 'gi50', 'cc50', 'ki', 'kd', 'mic', 'value', 'values', 'assay', 'binding',
    'activity', 'inhibition', 'potency', 'printed', 'per', 'cell', 'the', 'and', 'with', 'from', 'into',
})
PROTOCOL_CUES = re.compile(
    r'\b(?:assay\w*|protocol\w*|incubat\w*|determin\w*|measur\w*|detect\w*|readout|stain\w*|inject\w*|administ\w*|'
    r'dos(?:e|ed|ing)|wash\w*|buffer\w*|antibod\w*|concentrat\w*|titrat\w*|calculat\w*|curve|plates?|cells?|media|'
    r'temperature|minutes?|hours?|expressed|purified|label(?:ed|led)|fluorescence|luminescence|absorbance)\b',
    re.IGNORECASE,
)
LEGEND_CUES = re.compile(
    r'\b(?:where|represents?|represented|indicates?|indicated|denotes?|denoted|corresponds?|corresponding|means?|'
    r'defined|equal(?:s)? to|less than|greater than|below|above|between|range|inactive|active|not tested|'
    r'not determined|n/?a|nd|nt)\b|[<>≤≥]',
    re.IGNORECASE,
)
NUMERIC_VALUE = re.compile(r'^\s*[<>≤≥~]?\s*\d+(?:\.\d+)?(?:\s*[±]\s*\d+(?:\.\d+)?)?\s*$')
OTHER_CLASS = 'Other'
STANDARD = {
    'SPR': ('KD (µM)!', 'Binding class (y/w/n)!', 'kd (s-1)', 'ka (M-1s-1)', 'Rmax (RU)!', 'Stoichiometry', 'Max concentration tested (µM)!'),
    'Pharmacology': ('ACTmax (%)!', 'ACTmin (%)!', 'ACTmax conc (µM)!', 'ACTmin conc (µM)!', 'EC50 (µM)', 'IC50 (µM)', 'Emax (%)', 'Emin (%)',
                     'R-squared!', 'Slope', 'Z-prime!', 'Activity class!', 'Max concentration tested (µM)!', 'Plate ID'),
    'Cardiac ion channel': ('ACTmax (%)!', 'ACTmin (%)!', 'ACTmax conc (µM)!', 'ACTmin conc (µM)!', 'IC50 (µM)!', 'Fit confidence', 'Slope',
                            'R-squared', 'Activity class!', 'Max concentration tested (µM)!'),
    'Physicochemical': ('Solubility (µg/ml)!', 'LogD!', 'pKa1!', 'pKa1 category!', 'pKa2', 'pKa2 category', 'pKa3', 'pKa3 category'),
    'Binding': ('Fraction bound (%)!', 'Recovery (%)!'),
    'Metabolic and plasma stability': ('CLint (µl/min/million cells)!', 'CLint (µl/min/mg)!', 'T-half (min)!', 'Percent remaining (%)!'),
    'Permeability': ('Papp AB (10-6 cm/s)!', 'Papp BA (10-6 cm/s)!', 'AB recovery (%)!', 'BA recovery (%)!', 'Efflux ratio'),
    'In vitro DDI': ('IC50 (µM)!', 'Max concentration tested (µM)!', 'Time point (h)!', 'NOEL (µM)!', 'Fold increase!', 'F2 (µM)', 'Percent induction (%)',
                     'EC50 (µM)', 'Max effect', 'Max effect conc (µM)!', 'Comment'),
    'PK': ('Dose (mg/kg)!', 'AUC0-t (nM.h)!', 'AUCinf (nM.h)', 'C0 (nM)!', 'Clast (nM)!', 'Cmax (nM)!', 'Cmin (nM)!', 'T-half (h)', 'T-last (h)!',
           'Tmax (h)!', 'CL (ml/min/kg)', 'Vd (L/kg)', 'Vss (L/kg)', 'MRT (h)', 'Kp', 'Bioavailability (%)', 'Num study animals!'),
}
STANDARD_FIELDS = {name.rstrip('!'): mandatory == '!' for fields in STANDARD.values() for name, mandatory in ((f[:-1], f[-1]) for f in fields)}


def standard_fields(assay_class):
    return [name.rstrip('!') for name in STANDARD.get(assay_class, ())]


def standard_summary():
    lines = ['Standard assay classes and their result fields; an exclamation mark marks a mandatory field.']
    for assay_class, fields in STANDARD.items():
        lines.append(f'- {assay_class}: ' + '; '.join(fields) + '.')
    return '\n'.join(lines)


def missing_fields(assay_class, result_type, related):
    found = {squash(result_type)} | {squash(name) for name in related}
    return [name.rstrip('!') for name in STANDARD.get(assay_class, ()) if name.endswith('!') and squash(name.rstrip('!')) not in found]


def squash(text):
    return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKC', str(text)).lower())


def column_terms(column):
    terms = {}
    for part in str(column).split(' · '):
        for token in TERMS.findall(re.sub(r'\([^()]*\)', ' ', part)):
            key = squash(token)
            if len(key) < 2:
                continue
            weight = 0.5 if key in GENERIC_TERMS else 3 if re.search(r'\d|[A-Z]{2}', token) else 1
            terms[key] = max(terms.get(key, 0), weight)
    return sorted(terms.items())


def page_passages(markdown):
    text = re.sub(r'<table.*?</table>', ' ', str(markdown or ''), flags=re.S | re.IGNORECASE)
    text = re.sub(r'<img[^>]*>|</?div[^>]*>', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = html.unescape(unicodedata.normalize('NFKC', text))
    text = re.sub(r'\s*\$\s*([^$]*?)\s*\$', lambda match: re.sub(r'[\s{}^_]', '', match.group(1)), text)
    text = re.sub(r'\[\d+\]', ' ', text)
    blocks = [re.sub(r'\s+', ' ', block).strip() for block in re.split(r'\n\s*\n', text)]
    return [block for block in blocks if len(block) >= 12]


def is_heading(block):
    return len(block) <= 120 and not block.rstrip().endswith(('.', ':', ';'))


def passage_score(block, terms):
    haystack = squash(block)
    return sum(weight for term, weight in terms if term in haystack) + (1 if PROTOCOL_CUES.search(block) else 0)


def legend_score(block, symbols):
    score = 0
    for symbol in symbols:
        if re.fullmatch(r'\+', symbol):
            score += 2 if re.search(rf'(?<![\w+]){re.escape(symbol)}+(?![\w+])', block) else 0
        elif len(symbol) == 1:
            score += 1 if re.search(rf'(?<![A-Za-z]){re.escape(symbol)}(?![A-Za-z])', block) else 0
        else:
            score += 2 if re.search(rf'(?<![A-Za-z0-9]){re.escape(symbol)}(?![A-Za-z0-9])', block) else 0
    return score + (1 if LEGEND_CUES.search(block) else 0)


def column_symbols(values):
    return sorted({str(value).strip() for value in values if str(value or '').strip() and not NUMERIC_VALUE.match(str(value))})


def symbol_key(symbol):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', str(symbol))).lower()


def _take(candidates, limit, budget):
    chosen, used = [], 0
    for candidate in candidates:
        length = len(candidate['text'])
        if chosen and (len(chosen) >= limit or used + length > budget):
            continue
        chosen.append(candidate)
        used += length
    return chosen


def _scored(passages, score):
    return sorted(
        (dict(page=page, index=index, text=block, score=score(block))
         for page, blocks in passages.items() for index, block in enumerate(blocks)),
        key=lambda item: (-item['score'], item['page'], item['index']),
    )


def protocol_passages(passages, terms):
    chosen = []
    for candidate in _scored(passages, lambda block: passage_score(block, terms)):
        if candidate['score'] < 3:
            break
        blocks = passages[candidate['page']]
        text = candidate['text']
        if candidate['index'] and is_heading(blocks[candidate['index'] - 1]):
            text = f"{blocks[candidate['index'] - 1]} {text}"
        if candidate['index'] + 1 < len(blocks) and passage_score(blocks[candidate['index'] + 1], terms) >= 1.5:
            text = f"{text} {blocks[candidate['index'] + 1]}"
        if any(squash(text) in squash(item['text']) or squash(item['text']) in squash(text) for item in chosen):
            continue
        chosen.append({'page': candidate['page'], 'text': text})
        if len(chosen) >= MAX_METHOD_PASSAGES:
            break
    return _take(chosen, MAX_METHOD_PASSAGES, PASSAGE_CHARS)


def legend_passages(passages, symbols):
    if not symbols:
        return []
    scored = [item for item in _scored(passages, lambda block: legend_score(block, symbols)) if item['score'] >= 2]
    return [{key: item[key] for key in ('page', 'text')} for item in _take(scored, MAX_LEGEND_PASSAGES, LEGEND_CHARS)]


def protocol_pages(diagnostics):
    pages = set()
    for item in diagnostics or []:
        if not isinstance(item, dict) or not isinstance(item.get('page'), int):
            continue
        detection = item.get('llm_page_detection') if isinstance(item.get('llm_page_detection'), dict) else item
        if detection.get('has_protocol') is True:
            pages.add(item['page'])
    return sorted(pages)


def load_page_text(output_dir):
    try:
        data = json.loads((Path(output_dir) / PAGE_TEXT_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return {str(page): text for page, text in data.items() if isinstance(text, str)} if isinstance(data, dict) else {}


def save_page_text(output_dir, page_text):
    _save(Path(output_dir) / PAGE_TEXT_FILE, page_text)


def load_assay_context(output_dir):
    try:
        data = json.loads((Path(output_dir) / CONTEXT_FILE).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    return [item for item in data if isinstance(item, dict) and isinstance(item.get('column'), str)] if isinstance(data, list) else []


def save_assay_context(output_dir, context):
    _save(Path(output_dir) / CONTEXT_FILE, context)


def _save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
    temporary.replace(path)


def build_request(columns, passages):
    request_columns, sources, index = [], [], {}
    for number, column in enumerate(columns, 1):
        values = sorted({str(value).strip() for value in column.get('values') or [] if str(value or '').strip()})
        symbols = column_symbols(values)
        terms = column_terms(column['column'])
        found = protocol_passages(passages, terms) + legend_passages(passages, symbols)
        ids = []
        for item in found:
            key = (item['page'], item['text'])
            if key not in index:
                index[key] = f'p{len(sources) + 1}'
                sources.append({'id': index[key], 'page': item['page'], 'text': item['text']})
            ids.append(index[key])
        request_columns.append({
            'column_id': f'c{number}',
            'column': column['column'],
            'values': values[:20],
            'categorical': bool(symbols),
            'passages': list(dict.fromkeys(ids)),
        })
    return request_columns, sources


def describe_prompt(columns, sources):
    from utils.skill_prompt_loader import load_skill_reference

    prompt = load_skill_reference('biocheminsight-vision-models', f'references/{TASK}_prompt.md')
    prompt += '\n\n' + standard_summary() + '\n'
    prompt += '\nPassages are OCR text of the result pages and of pages describing assay methods.\n'
    for entry in sources:
        prompt += f"[{entry['id']}] PDF page {entry['page']}: {entry['text']}\n"
    prompt += '\nColumns:\n'
    for column in columns:
        prompt += json.dumps(column, ensure_ascii=False) + '\n'
    return prompt


def response_schema(column_ids):
    text = {'type': 'string'}
    pairs = {
        'type': 'array',
        'items': {
            'type': 'object',
            'additionalProperties': False,
            'required': ['symbol', 'meaning'],
            'properties': {'symbol': text, 'meaning': text},
        },
    }
    citations = {
        'type': 'array',
        'items': {
            'type': 'object',
            'additionalProperties': False,
            'required': ['passage', 'quote'],
            'properties': {'passage': text, 'quote': text},
        },
    }
    related = {
        'type': 'array',
        'items': {
            'type': 'object',
            'additionalProperties': False,
            'required': ['name', 'passage', 'quote'],
            'properties': {'name': text, 'passage': text, 'quote': text},
        },
    }
    return {
        'type': 'object',
        'additionalProperties': False,
        'required': ['assays'],
        'properties': {
            'assays': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'additionalProperties': False,
                    'required': ['column_id', 'assay_class', 'result_type', 'unit', 'method', 'data_analysis',
                                 'value_meaning', 'legend', 'related_results', 'evidence'],
                    'properties': {
                        'column_id': {'type': 'string', 'enum': column_ids},
                        'assay_class': {'type': 'string', 'enum': [*STANDARD, OTHER_CLASS]},
                        'result_type': text,
                        'unit': text,
                        'method': text,
                        'data_analysis': text,
                        'value_meaning': text,
                        'legend': pairs,
                        'related_results': related,
                        'evidence': citations,
                    },
                },
            },
        },
    }


def _mentions(name, quote):
    tokens = set(re.findall(r'[a-z]{4,}', name.lower()))
    return not tokens or bool(tokens & set(re.findall(r'[a-z]{4,}', quote.lower())))


def _normal(text):
    text = unicodedata.normalize('NFKC', str(text)).replace('’', "'").replace('“', '"').replace('”', '"')
    return re.sub(r'[^a-z0-9]', '', text.lower())


def _verified(rows, texts, pages):
    verified = []
    for row in rows:
        if not isinstance(row, dict) or row.get('passage') not in texts or not isinstance(row.get('quote'), str):
            continue
        quote = _normal(row['quote'])
        if quote and quote in texts[row['passage']]:
            verified.append({'page': pages[row['passage']], 'quote': row['quote'].strip()[:240]})
    return verified


def standard_name(assay_class, name):
    key = squash(name)
    fields = standard_fields(assay_class)
    if key in [squash(field) for field in fields]:
        return next(field for field in fields if squash(field) == key)
    base = squash(re.sub(r'\([^()]*\)', '', name))
    return next((field for field in fields if squash(re.sub(r'\([^()]*\)', '', field)) == base), None)


def parse_response(text, columns, sources):
    from utils.model_harness import extract_json_content

    content = extract_json_content(text)
    if content is None:
        raise ValueError('Assay description returned no JSON object')
    payload = json.loads(content)
    items = payload.get('assays') if isinstance(payload, dict) else None
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ValueError('Assay description requires an assays list of objects')
    by_id = {item.get('column_id'): item for item in items}
    if len(by_id) != len(items) or set(by_id) != {column['column_id'] for column in columns}:
        raise ValueError('Assay description must cover every column exactly once')
    pages = {entry['id']: entry['page'] for entry in sources}
    texts = {entry['id']: _normal(entry['text']) for entry in sources}
    result = []
    for column in columns:
        item = by_id[column['column_id']]
        text_keys = ('assay_class', 'result_type', 'unit', 'method', 'data_analysis', 'value_meaning')
        if not all(isinstance(item.get(key), str) for key in text_keys):
            raise ValueError('Assay description requires text class, result type, unit, method and value fields')
        if not all(isinstance(item.get(key), list) for key in ('legend', 'related_results', 'evidence')):
            raise ValueError('Assay description requires legend, related result and evidence lists')
        assay_class = item['assay_class'] if item['assay_class'] in STANDARD else OTHER_CLASS
        result_type = standard_name(assay_class, item['result_type']) or item['result_type'].strip()
        symbols = {symbol_key(symbol) for symbol in column_symbols(column['values'])}
        legend = [
            {'symbol': row['symbol'].strip(), 'meaning': row['meaning'].strip()}
            for row in item['legend']
            if isinstance(row, dict) and isinstance(row.get('symbol'), str) and isinstance(row.get('meaning'), str)
            and row['meaning'].strip() and symbol_key(row['symbol']) in symbols
        ]
        related = []
        for row in item['related_results']:
            name = standard_name(assay_class, str(row.get('name') or '')) if isinstance(row, dict) else None
            verified = _verified([row], texts, pages) if name else []
            if verified and squash(name) != squash(result_type) and _mentions(name, verified[0]['quote']):
                related.append({'name': name, **verified[0]})
        evidence = _verified(item['evidence'], texts, pages)
        method, analysis = item['method'].strip(), item['data_analysis'].strip()
        if not evidence:
            method = analysis = ''
        meaning = item['value_meaning'].strip()
        result.append({
            'column': column['column'],
            'assay_class': assay_class,
            'result_type': result_type,
            'unit': item['unit'].strip(),
            'method': method,
            'data_analysis': analysis,
            'value_meaning': meaning,
            'legend': legend,
            'related_results': related[:8],
            'standard_missing': missing_fields(assay_class, result_type, [row['name'] for row in related]),
            'protocol_pages': sorted({entry['page'] for entry in evidence}),
            'evidence': evidence[:6],
            'status': 'described' if method or analysis else 'values' if legend or meaning else 'not_described',
        })
    return result


def describe_task_assays(
    pdf_file,
    output_dir,
    lang,
    values_by_column,
    protocol,
    result_pages,
    *,
    audit_path=None,
    check_cancel=None,
):
    from utils.llm_utils import run_text_json_task
    from utils.measurement_evidence import is_result_label

    columns = [
        {'column': column, 'values': list(values)}
        for column, values in (values_by_column or {}).items()
        if column != 'COMPOUND_ID' and is_result_label(column) and any(str(value or '').strip() for value in values)
    ]
    protocol = sorted({int(page) for page in (protocol or []) if int(page)})
    result_pages = sorted({int(page) for page in (result_pages or []) if int(page)})
    if not columns or not protocol:
        return []
    page_text = load_page_text(output_dir)
    missing = [page for page in sorted(set(protocol) | set(result_pages)) if not page_text.get(str(page), '').strip()]
    if missing:
        if check_cancel:
            check_cancel()
        from pipeline import load_assay_name_sources

        page_text.update({str(page): text for page, text in load_assay_name_sources(pdf_file, missing, str(output_dir), lang, check_cancel=check_cancel).items()})
        save_page_text(output_dir, page_text)
    passages = {page: blocks for page in sorted(set(protocol) | set(result_pages)) if (blocks := page_passages(page_text.get(str(page))))}
    request_columns, sources = build_request(columns, passages)
    if not any(column['passages'] for column in request_columns):
        return []
    described = run_text_json_task(
        task_name=TASK,
        prompt=describe_prompt(request_columns, sources),
        parser=lambda text: parse_response(text, request_columns, sources),
        response_schema=response_schema([column['column_id'] for column in request_columns]),
        audit_path=audit_path,
        timeout_seconds=150,
        metadata={
            'column_count': len(request_columns),
            'passage_count': len(sources),
            'protocol_pages': protocol,
            'result_pages': result_pages,
            'source_sha256': hashlib.sha256(json.dumps(sources, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16],
        },
    )
    save_assay_context(output_dir, described)
    return described
