import { measurementSubject } from './measurements';
export function evidencePages(records: ReadonlyArray<Record<string, unknown>>): number[] {
  const pages = new Set<number>();
  const add = (value: unknown) => {
    if (Array.isArray(value)) { value.forEach(add); return; }
    if (typeof value === 'number' || typeof value === 'string') {
      const text = String(value).trim();
      if (text.startsWith('[')) {
        try { const parsed = JSON.parse(text); if (Array.isArray(parsed)) { parsed.forEach(add); return; } } catch { /* Plain page list. */ }
      }
      for (const token of text.split(/[,;\s]+/)) {
        const range = /^(\d+)[-–](\d+)$/.exec(token);
        if (range) {
          const first = Number(range[1]), last = Number(range[2]);
          if (first > 0 && last >= first && last - first <= 2000) for (let page = first; page <= last; page++) pages.add(page);
        } else {
          const page = Number(token);
          if (Number.isInteger(page) && page > 0) pages.add(page);
        }
      }
    }
  };
  for (const record of records) {
    add(record.PAGE_NUM ?? record.page_num ?? record.page);
    add(record.source_pages); add(record.MARKUSH_SCAFFOLD_PAGE); add(record.RESULT_SOURCE_PAGES);
    add(record.SEQUENCE_EVIDENCE_PAGES);
    for (const [field, value] of Object.entries(record)) {
      if (field.endsWith('__source_page')) add(value);
    }
    if (record.BIOACTIVITY_OBSERVATIONS) {
      try {
        const observations = typeof record.BIOACTIVITY_OBSERVATIONS === 'string' ? JSON.parse(record.BIOACTIVITY_OBSERVATIONS) : record.BIOACTIVITY_OBSERVATIONS;
        if (Array.isArray(observations)) for (const observation of observations) {
          if (!observation || typeof observation !== 'object') continue;
          add(observation.page ?? observation.page_num ?? observation.PAGE_NUM); add(observation.source_pages);
        }
      } catch { /* Optional metadata. */ }
    }
  }
  return [...pages];
}

export function readEvidenceRect(content: string, page: number) {
  const data = JSON.parse(atob(content));
  if (data?.page != null && Number(data.page) !== page) return null;
  return normalizeEvidenceRect(data);
}

function normalizeEvidenceRect(coordinates: { box?: unknown; page_width?: unknown; page_height?: unknown }) {
  const { box, page_width: width, page_height: height } = coordinates ?? {};
  if (!Array.isArray(box) || box.length !== 4 || !box.every(Number.isFinite)
    || typeof width !== 'number' || typeof height !== 'number'
    || !Number.isFinite(width) || !Number.isFinite(height)) return null;
  const [left, top, right, bottom] = box;
  if (!(0 <= left && left < right && right <= width && 0 <= top && top < bottom && bottom <= height)) return null;
  return { x: left / width, y: top / height, w: (right - left) / width, h: (bottom - top) / height };
}

export function sourceRect(raw: unknown, page: number) {
  if (!Number.isSafeInteger(page) || page <= 0) return;
  try {
    const data = typeof raw === 'string' ? JSON.parse(raw) : raw;
    const cell = Array.isArray(data)
      ? data.find(region => Number(region?.page) === page)
      : data?.[page] ?? data;
    if (cell?.page != null && Number(cell.page) !== page) return;
    return normalizeEvidenceRect({ box: cell?.box, page_width: 1, page_height: 1 }) ?? undefined;
  } catch {
    return;
  }
}

export function highlightRect(rect: { x: number; y: number; w: number; h: number }) {
  const width = Math.max(rect.w + rect.h * 0.5, 0.014);
  const height = Math.max(rect.h * 1.15, 0.014);
  const centreX = rect.x + rect.w / 2, centreY = rect.y + rect.h / 2;
  const x = Math.max(0, Math.min(1 - width, centreX - width / 2));
  const y = Math.max(0, Math.min(1 - height, centreY - height / 2));
  return { x, y, w: width, h: height };
}

export function observationSources(record: Record<string, unknown>, column: string) {
  let items;
  try {
    const raw = record.BIOACTIVITY_OBSERVATIONS;
    items = typeof raw === 'string' ? JSON.parse(raw) : raw;
  } catch {
    return [];
  }
  if (!Array.isArray(items)) return [];
  const sources = items.flatMap(item => {
    if (!item || item.column !== column || item.association_status === 'needs_review'
      || item.subject_id !== measurementSubject(record)) return [];
    const pages = evidencePages([{ page: item.page ?? item.source_page, source_pages: item.source_pages }]);
    return measurementSources(item.source_cell, pages);
  });
  return sources.sort((a, b) => Number(Boolean(b.rect)) - Number(Boolean(a.rect)));
}

export function measurementSources(raw: unknown, pages: number[]) {
  let cell = raw;
  if (typeof raw === 'string' && raw) {
    try {
      cell = JSON.parse(raw);
    } catch {
      cell = null;
    }
  }
  const regions = Array.isArray(cell) ? cell : [cell];
  const targets = regions.flatMap(region => {
    if (!region || typeof region !== 'object') return [];
    const candidates = region.box
      ? [Number(region.page ?? (pages.length === 1 ? pages[0] : undefined))]
      : Object.keys(region).map(Number);
    return candidates.flatMap(page => {
      if (pages.length && !pages.includes(page)) return [];
      const rect = sourceRect(region, page);
      const warning = typeof region.warning === 'string' ? region.warning : '';
      return rect ? [{ page, rect, warning }] : [];
    });
  });
  const located = new Set(targets.map(target => target.page));
  return [...targets, ...pages.filter(page => !located.has(page)).map(page => ({ page, rect: undefined, warning: '' }))];
}
