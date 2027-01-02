from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

from utils.assay_columns import fold_text
from utils.markdown_text import strip_html_tags

TASK = 'describe_assays'
CONTEXT_FILE = 'assay_context.json'
CONTEXT_VERSION = 1
PAGE_TEXT_FILE = 'assay_page_contents.json'
PASSAGE_CHARS = 4500
LEGEND_CHARS = 1800
MAX_METHOD_PASSAGES = 4
MAX_LEGEND_PASSAGES = 3
STEP_COLUMNS = 6
STEP_CHARS = 40000
TERMS = re.compile(r'[A-Za-z][A-Za-z0-9]*(?:[_{][-A-Za-z0-9}]*(?:[}/][-A-Za-z0-9]+)*)?(?:[-/][A-Za-z0-9]+)*')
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
NUMERIC_VALUE = re.compile(r'^\s*[<>≤≥~]?\s*\d+(?:\.\d+)?(?:\s*[±]\s*\d+(?:\.\d+)?)?(?:\s*(?:[-–—]|to)\s*\d+(?:\.\d+)?)?\s*$')
UNIT_PART = re.compile(r'\s*\([^()]*\)')
PARENTHESIS = re.compile(r'\(([^()]*)\)')
IDENTITY_COLUMNS = frozenset({'COMPOUND_ID', 'RECORD_ID', 'SUBJECT_ID'})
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


def standard_fields(assay_class):
    return [name.rstrip('!') for name in STANDARD.get(assay_class, ())]


def standard_summary():
    lines = ['Standard assay classes and their result fields; an exclamation mark marks a mandatory field.']
    for assay_class, fields in STANDARD.items():
        lines.append(f'- {assay_class}: ' + '; '.join(fields) + '.')
    return '\n'.join(lines)


def missing_fields(assay_class, result_field, related):
    found = {result_field, *related}
    return [field.rstrip('!') for field in STANDARD.get(assay_class, ()) if field.endswith('!') and field.rstrip('!') not in found]




def field_base(name):
    return fold_text(UNIT_PART.sub('', str(name)))


def field_unit(name):
    match = PARENTHESIS.search(str(name))
    return match.group(1) if match else ''


def column_terms(column):
    terms = {}
    for part in str(column).split(' · '):
        for token in TERMS.findall(re.sub(r'\([^()]*\)', ' ', part)):
            key = fold_text(token)
            if len(key) < 2:
                continue
            weight = 0.5 if key in GENERIC_TERMS else 3 if re.search(r'\d|[A-Z]{2}', token) else 1
            terms[key] = max(terms.get(key, 0), weight)
    return sorted(terms.items())


def page_passages(markdown):
    text = re.sub(r'<table.*?</table>', ' ', str(markdown or ''), flags=re.S | re.IGNORECASE)
    text = html.unescape(unicodedata.normalize('NFKC', strip_html_tags(text)))
    text = re.sub(r'\s*\$\s*([^$]*?)\s*\$', lambda match: re.sub(r'[\s{}^_]', '', match.group(1)), text)
    text = re.sub(r'\[\d+\]', ' ', text)
    blocks = [re.sub(r'\s+', ' ', block).strip() for block in re.split(r'\n\s*\n', text)]
    return [block for block in blocks if len(block) >= 12]


def is_heading(block):
    return len(block) <= 120 and not block.rstrip().endswith(('.', ':', ';'))


def passage_score(block, terms):
    haystack = fold_text(block)
    return sum(weight for term, weight in terms if term in haystack) + (1 if PROTOCOL_CUES.search(block) else 0)


def legend_score(block, symbols):
    score = 0
    for symbol in symbols:
        if re.fullmatch(r'\+', symbol):
            score += 2 if re.search(rf'(?<![\w+]){re.escape(symbol)}+(?![\w+])', block) else 0
        elif len(symbol) == 1:
            score += 1 if re.search(rf'(?<![A-Za-z°]){re.escape(symbol)}(?![A-Za-z])', block, re.IGNORECASE) else 0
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
        if any(fold_text(text) in fold_text(item['text']) or fold_text(item['text']) in fold_text(text) for item in chosen):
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
    if not isinstance(data, dict) or data.get('version') != CONTEXT_VERSION or not isinstance(data.get('items'), list):
        return []
    return [item for item in data['items'] if isinstance(item, dict) and isinstance(item.get('column'), str)]


def save_assay_context(output_dir, context):
    _save(Path(output_dir) / CONTEXT_FILE, {'version': CONTEXT_VERSION, 'items': context})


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




def _verified(rows, texts, pages):
    verified = []
    for row in rows:
        if not isinstance(row, dict) or row.get('passage') not in texts or not isinstance(row.get('quote'), str):
            continue
        quote = fold_text(row['quote'])
        if quote and quote in texts[row['passage']]:
            item = {'page': pages[row['passage']], 'quote': row['quote'].strip()[:240]}
            if item not in verified:
                verified.append(item)
    return verified


def standard_field(assay_class, name, unit=''):
    fields = [field for field in standard_fields(assay_class) if field_base(field) == field_base(name)]
    if not fields:
        return None
    return next((field for field in fields if unit and fold_text(field_unit(field)) == fold_text(unit)), fields[0])


def result_label(field, unit):
    own = field_unit(field)
    if own and unit and fold_text(own) != fold_text(unit):
        return f"{UNIT_PART.sub('', field).strip()} ({str(unit).strip()})"
    return field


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
    texts = {entry['id']: fold_text(entry['text']) for entry in sources}
    result = []
    for column in columns:
        item = by_id[column['column_id']]
        text_keys = ('assay_class', 'result_type', 'unit', 'method', 'data_analysis', 'value_meaning')
        if not all(isinstance(item.get(key), str) for key in text_keys):
            raise ValueError('Assay description requires text class, result type, unit, method and value fields')
        if not all(isinstance(item.get(key), list) for key in ('legend', 'related_results', 'evidence')):
            raise ValueError('Assay description requires legend, related result and evidence lists')
        assay_class = item['assay_class'] if item['assay_class'] in STANDARD else OTHER_CLASS
        unit = item['unit'].strip()
        field = standard_field(assay_class, item['result_type'], unit)
        result_type = result_label(field, unit) if field else item['result_type'].strip()
        symbols = {symbol_key(symbol) for symbol in column_symbols(column['values'])}
        legend = [
            {'symbol': row['symbol'].strip(), 'meaning': row['meaning'].strip()}
            for row in item['legend']
            if isinstance(row, dict) and isinstance(row.get('symbol'), str) and isinstance(row.get('meaning'), str)
            and row['meaning'].strip() and symbol_key(row['symbol']) in symbols
        ]
        related = []
        for row in item['related_results']:
            name = standard_field(assay_class, str(row.get('name') or ''), field_unit(row.get('name') or '')) if isinstance(row, dict) else None
            verified = _verified([row], texts, pages) if name and name != field else []
            if verified and _mentions(name, verified[0]['quote']):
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
            'unit': unit,
            'method': method,
            'data_analysis': analysis,
            'value_meaning': meaning,
            'legend': legend,
            'related_results': related[:8],
            'standard_missing': missing_fields(assay_class, field, [row['name'] for row in related]),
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
    from utils.llm_utils import LLM_TEXT_MODEL_CONCURRENCY, run_text_json_task
    from utils.measurement_evidence import is_result_label
    from utils.model_steps import run_item_steps

    columns = [
        {'column': column, 'values': list(values)}
        for column, values in (values_by_column or {}).items()
        if column not in IDENTITY_COLUMNS and '__' not in column and is_result_label(column)
        and any(str(value or '').strip() for value in values)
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

    def request_of(group):
        request_columns, sources = build_request(group, passages)
        return describe_prompt(request_columns, sources), request_columns, sources

    def send(group, depth):
        if check_cancel:
            check_cancel()
        prompt, request_columns, sources = request_of(group)
        return run_text_json_task(
            task_name=TASK,
            prompt=prompt,
            parser=lambda text: parse_response(text, request_columns, sources),
            response_schema=response_schema([column['column_id'] for column in request_columns]),
            audit_path=audit_path,
            timeout_seconds=150,
            metadata={
                'column_count': len(request_columns),
                'passage_count': len(sources),
                'split': depth,
                'protocol_pages': protocol,
                'result_pages': result_pages,
                'source_sha256': hashlib.sha256(json.dumps(sources, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16],
            },
        )

    def salvage(group, exc):
        prompt, request_columns, sources = request_of(group)
        assays = (exc.complete[0] if exc.complete else {}).get('assays')
        if not isinstance(assays, list):
            return ()
        kept = 0
        for item in assays:
            if kept >= len(group) or not isinstance(item, dict) or item.get('column_id') != request_columns[kept]['column_id']:
                break
            kept += 1
        if not kept:
            return ()
        described = json.dumps({'assays': assays[:kept]})
        try:
            return group[:kept], parse_response(described, request_columns[:kept], sources)
        except ValueError:
            return ()

    described = run_item_steps(
        columns, lambda group: len(request_of(group)[0]), send,
        size=STEP_COLUMNS, budget=STEP_CHARS, concurrency=LLM_TEXT_MODEL_CONCURRENCY, salvage=salvage, reasks=1,
    )
    save_assay_context(output_dir, described)
    return described
